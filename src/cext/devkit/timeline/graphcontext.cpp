#include <xpool/devkit/timeline/graphcontext.hpp>

#include <algorithm>
#include <utility>

#include <xpool/arena.hpp>
#include <xpool/devkit/timeline/graphidentity.hpp>

namespace xpool::devkit::timeline {

std::size_t GraphContextWord::array_bytes(std::size_t capacity) {
  if (capacity == 0)
    throw CollectionError(CollectionErrorCode::ResourceBudget, 0, "xpool graph context capacity must be positive");
  return MemoryBudget::array_bytes(capacity, sizeof(GraphContextWord), xpool::arena::kAllocationAlignment);
}

std::size_t GraphContextPool::host_slot_bytes(std::size_t capacity) {
  if (capacity == 0 || capacity > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(Slot))
    throw CollectionError(CollectionErrorCode::ResourceBudget, 0, "xpool graph context host capacity is invalid");
  return MemoryBudget::array_bytes(capacity, sizeof(Slot), alignof(Slot));
}

std::shared_ptr<GraphContextPool> GraphContextPool::create(std::shared_ptr<MemoryBudget> host, RegisteredProcess owner,
                                                           std::size_t capacity) {
  const auto zero_uuid = [](const auto &uuid) {
    return std::all_of(uuid.begin(), uuid.end(), [](auto byte) { return byte == std::byte{0}; });
  };
  if (!host || owner.host.producer == 0 || owner.host.clock_domain_id == 0 || zero_uuid(owner.host.run_id) ||
      zero_uuid(owner.process.creation_id) || zero_uuid(owner.process.host_creation_id) || owner.process.pid == 0 ||
      (owner.process.runtime_role != xpool::RuntimeRole::Instance &&
       owner.process.runtime_role != xpool::RuntimeRole::FfnAgent))
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, owner.host.producer,
                          "xpool graph context requires its registered graph-owning Host source and shared budget");
  (void)host_slot_bytes(capacity);
  return make_budgeted_shared<GraphContextPool>(host, MemoryKind::Control, owner.host.producer, ConstructionKey{}, host,
                                                owner.host, capacity);
}

GraphContextPool::GraphContextPool(ConstructionKey, std::shared_ptr<MemoryBudget> host, BatchSource source,
                                   std::size_t capacity)
    : host_(std::move(host)), source_(source), resource_(*host_, MemoryKind::Control, source.producer),
      slots_(&resource_) {
  slots_.resize(capacity);
}

std::optional<GraphContextPool::Token> GraphContextPool::try_reserve(GraphContextInput input) {
  if (input.stream_ordinal == 0 || input.execution_sequence == GraphExecutionSequence::device_bit ||
      (input.execution_sequence == 0 && input.template_sequence == 0))
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, source_.producer,
                          "xpool graph context requires an assigned execution or construction template and Stream");
  const auto lock = std::lock_guard{mutex_};
  if (stopped_)
    return std::nullopt;
  for (auto index = std::size_t{0}; index < slots_.size(); ++index) {
    auto &slot = slots_[index];
    if (slot.phase != Phase::Free)
      continue;
    const auto generation = GraphContextWord{.slot_generation = slot.generation}.next_generation();
    if (generation == 0)
      continue;
    retained_ = shared_from_this();
    slot = {generation, input, Phase::Reserved};
    ++active_;
    return Token{retained_, index, generation};
  }
  return std::nullopt;
}

const GraphContextPool::Slot &GraphContextPool::require_live(const Token &token) const {
  if (token.owner_.get() != this || token.index_ >= slots_.size())
    throw CollectionError(CollectionErrorCode::InvalidRelease, source_.producer,
                          "xpool graph context token belongs to another owner");
  const auto &slot = slots_[token.index_];
  if (slot.phase == Phase::Free || slot.generation != token.generation_)
    throw CollectionError(CollectionErrorCode::InvalidRelease, source_.producer, "xpool graph context token is stale");
  return slot;
}

GraphContextPool::Slot &GraphContextPool::require_live(const Token &token) {
  (void)std::as_const(*this).require_live(token);
  return slots_[token.index_];
}

GraphContextInput GraphContextPool::description(const Token &token) const {
  const auto lock = std::lock_guard{mutex_};
  return require_live(token).input;
}

void GraphContextPool::submit(const Token &token) {
  const auto lock = std::lock_guard{mutex_};
  auto &slot = require_live(token);
  if (slot.phase != Phase::Reserved)
    throw CollectionError(CollectionErrorCode::InvalidRelease, source_.producer,
                          "xpool graph context submission requires an unsubmitted reservation");
  slot.phase = Phase::Submitted;
}

void GraphContextPool::mark_uncertain(const Token &token) {
  const auto lock = std::lock_guard{mutex_};
  auto &slot = require_live(token);
  if (slot.phase != Phase::Submitted && slot.phase != Phase::Uncertain)
    throw CollectionError(CollectionErrorCode::InvalidRelease, source_.producer,
                          "xpool graph context uncertainty requires prior submission");
  slot.phase = Phase::Uncertain;
  stopped_ = true;
}

void GraphContextPool::finish(Slot &slot) {
  slot.input = {};
  slot.phase = Phase::Free;
  --active_;
  if (active_ == 0)
    retained_.reset();
}

void GraphContextPool::cancel(const Token &token) {
  const auto lock = std::lock_guard{mutex_};
  auto &slot = require_live(token);
  if (slot.phase != Phase::Reserved)
    throw CollectionError(CollectionErrorCode::InvalidRelease, source_.producer,
                          "xpool graph context cannot cancel potentially submitted work");
  finish(slot);
}

bool GraphContextPool::retire(const Token &token, bool users_retired) {
  const auto lock = std::lock_guard{mutex_};
  auto &slot = require_live(token);
  if (slot.phase != Phase::Submitted && slot.phase != Phase::Uncertain)
    throw CollectionError(CollectionErrorCode::InvalidRelease, source_.producer,
                          "xpool graph context retirement requires prior submission");
  if (!users_retired)
    return false;
  finish(slot);
  return true;
}

void GraphContextPool::stop() {
  const auto lock = std::lock_guard{mutex_};
  stopped_ = true;
}

GraphContextPool::Report GraphContextPool::report() const {
  const auto lock = std::lock_guard{mutex_};
  auto result = Report{slots_.size(), 0, 0, 0, 0, stopped_};
  for (const auto &slot : slots_) {
    result.reserved += slot.phase == Phase::Reserved;
    result.submitted += slot.phase == Phase::Submitted;
    result.uncertain += slot.phase == Phase::Uncertain;
    result.exhausted +=
        slot.phase == Phase::Free && GraphContextWord{.slot_generation = slot.generation}.next_generation() == 0;
  }
  return result;
}

} // namespace xpool::devkit::timeline
