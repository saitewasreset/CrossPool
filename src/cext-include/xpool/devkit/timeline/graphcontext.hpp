#pragma once

/// \file xpool/devkit/timeline/graphcontext.hpp
/// \brief Bounded Host ownership of Graph Context reservations and reuse.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <memory_resource>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include <xpool/devkit/timeline/identity.hpp>
#include <xpool/devkit/timeline/resource.hpp>
#include <xpool/macros.hpp>

namespace xpool::devkit::timeline {

/// C0 Device Context states; Host submission tracking is a separate mechanism.
enum class GraphContextState : std::uint32_t { Free = 0, Reserved = 1, Committed = 2 };

/// Recommended C0 process-wide Device slot, not IPC or an Event wire encoding.
/// Access requires Stream ordering or quiescence. Generation is a reuse token,
/// never a seqlock or permission to sample live storage. This layer only sizes
/// the array; it performs no Device allocation, installation or diagnostics.
struct alignas(8) GraphContextWord {
  /// Positive generation of this slot's current reservation; initially zero.
  std::uint64_t slot_generation = 0;
  /// Execution identity, or zero for construction-only Capture.
  std::uint64_t execution_sequence = 0;
  /// Template identity; zero only when execution has no template.
  std::uint64_t template_sequence = 0;
  /// Registered process-local Stream identity, never a raw CUDA handle.
  std::uint64_t stream_ordinal = 0;
  /// Publication state installed by the eventual Stream owner.
  GraphContextState state = GraphContextState::Free;
  /// Explicit zero padding of the recommended C0 layout.
  std::uint32_t padding = 0;

  /// Next positive slot generation, or zero when this slot cannot be reused.
  XPOOL_HOST_DEVICE_FN constexpr std::uint64_t next_generation() const noexcept {
    return slot_generation == std::numeric_limits<std::uint64_t>::max() ? 0 : slot_generation + 1;
  }
  /// Aligned allocation request for this array only; excludes binding/counter/
  /// upload/completion allocations that their actual owners must also admit.
  /// \throws CollectionError resource_budget for zero/overflowing capacity.
  static std::size_t array_bytes(std::size_t capacity);
};

/// Already assigned identity facts consumed by Context admission. Capture uses
/// execution zero and a positive template; Eager has a positive execution and
/// template zero. Mode and metadata coverage remain with the execution adapter.
struct GraphContextInput {
  /// Assigned execution, or zero for construction-only Capture.
  std::uint64_t execution_sequence = 0;
  /// Registered template, or zero for a template-free execution.
  std::uint64_t template_sequence = 0;
  /// Positive registered Stream ordinal in the actual Graph-owning process.
  std::uint64_t stream_ordinal = 0;
  bool operator==(const GraphContextInput &) const = default;
};

/// One actual Graph owner's fixed Host control table. All methods serialize
/// under a Host mutex; they are not Device/production Hook entry points. Create
/// once using a registered Instance/FfnAgent Host source and the common budget.
/// No CUDA resource, producer registry, collector, writer or shutdown deadline
/// is owned here. Live reservations retain the table until explicit retirement.
class GraphContextPool : public std::enable_shared_from_this<GraphContextPool> {
  class ConstructionKey {
    friend class GraphContextPool;
    ConstructionKey() = default;
  };

public:
  /// A fixed slot/generation bound to its original retained pool. Copying a token
  /// does not create another reservation; all copies become stale on retirement.
  class Token {
  public:
    /// Index into this owner's fixed slot table, meaningful with generation().
    std::size_t index() const noexcept { return index_; }
    /// Positive reuse generation, never an execution or publication sequence.
    std::uint64_t generation() const noexcept { return generation_; }

  private:
    friend class GraphContextPool;
    Token(std::shared_ptr<GraphContextPool> owner, std::size_t index, std::uint64_t generation)
        : owner_(std::move(owner)), index_(index), generation_(generation) {}
    std::shared_ptr<GraphContextPool> owner_;
    std::size_t index_;
    std::uint64_t generation_;
  };

  /// Host control facts, not a Device memory snapshot or public quality schema.
  struct Report {
    /// Fixed simultaneous Context capacity.
    std::size_t capacity;
    /// Reservations with no possible submitted access yet.
    std::size_t reserved;
    /// Reservations potentially accessed by enqueued work.
    std::size_t submitted;
    /// Submitted reservations whose completion could not be established.
    std::size_t uncertain;
    /// Free slots permanently unavailable because their generation exhausted.
    std::size_t exhausted;
    /// New reservations are rejected; existing users still require retirement.
    bool stopped;
    bool operator==(const Report &) const = default;
  };

  /// Admit the fixed table and actual shared object/control block using the
  /// supplied ledger. No storage is allocated during reservation or transition.
  /// \throws CollectionError for invalid registration, geometry or admission.
  static std::shared_ptr<GraphContextPool> create(std::shared_ptr<MemoryBudget> host, RegisteredProcess owner,
                                                  std::size_t capacity);
  GraphContextPool(const GraphContextPool &) = delete;
  GraphContextPool &operator=(const GraphContextPool &) = delete;
  /// Pure demand for the Host slot array, excluding the separately charged
  /// implementation-sized shared owner/control block.
  /// \throws CollectionError resource_budget for zero/overflowing capacity.
  static std::size_t host_slot_bytes(std::size_t capacity);
  /// Reserve one distinct slot. Full/stopped returns null without waiting for
  /// storage or changing existing slots. Identity allocation is the caller's
  /// independent responsibility. Construction-only input is explicitly allowed.
  /// \throws CollectionError metadata_unavailable for invalid identity shape.
  std::optional<Token> try_reserve(GraphContextInput input);
  /// Retained Host input, not a live Device read or an installation proof.
  /// \throws CollectionError invalid_release for foreign/stale tokens.
  GraphContextInput description(const Token &token) const;
  /// Mark possible access BEFORE any enqueuing call. An enqueue failure must
  /// retain this reservation unless all access is subsequently proven retired.
  /// \throws CollectionError invalid_release for an invalid transition/token.
  void submit(const Token &token);
  /// Record unknown completion and close admission without releasing anything.
  /// Repetition is harmless for the same live uncertain reservation.
  /// \throws CollectionError invalid_release unless previously submitted.
  void mark_uncertain(const Token &token);
  /// Cancel only a reservation that has never been submitted. Consumed reuse
  /// generations are not returned. This is not an enqueue-failure rollback.
  /// \throws CollectionError invalid_release for submitted/stale/foreign input.
  void cancel(const Token &token);
  /// Retire submitted/uncertain slot contents only when the actual owner proves
  /// all accesses ended. False preserves state and charges. Captured-address
  /// retirement and Device allocation release are separate future responsibilities.
  /// \throws CollectionError invalid_release for reserved/stale/foreign input.
  bool retire(const Token &token, bool users_retired);
  /// Stop new reservations while permitting cancellation/proven retirement.
  void stop();
  /// Inspect serialized Host bookkeeping only, with no Device query or wait.
  Report report() const;
  /// Immutable registered Host Producer shared by this process's Graph events.
  const BatchSource &source() const noexcept { return source_; }
  /// Allocator-only constructor. Use create() for identity validation/admission.
  GraphContextPool(ConstructionKey, std::shared_ptr<MemoryBudget> host, BatchSource source, std::size_t capacity);

private:
  enum class Phase { Free, Reserved, Submitted, Uncertain };
  struct Slot {
    std::uint64_t generation = 0;
    GraphContextInput input{};
    Phase phase = Phase::Free;
  };
  const Slot &require_live(const Token &token) const;
  Slot &require_live(const Token &token);
  void finish(Slot &slot);
  const std::shared_ptr<MemoryBudget> host_;
  const BatchSource source_;
  BudgetMemoryResource resource_;
  std::pmr::vector<Slot> slots_;
  mutable std::mutex mutex_;
  std::size_t active_ = 0;
  bool stopped_ = false;
  // One bounded self-reference prevents destructor-based retirement when all
  // external references are dropped. The last explicit finish breaks it.
  std::shared_ptr<GraphContextPool> retained_;
};

} // namespace xpool::devkit::timeline
