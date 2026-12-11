#include <xpool/devkit/timeline/graphcontext.hpp>

#include <memory_resource>
#include <utility>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <xpool/devkit/timeline/attachments.hpp>
#include <xpool/devkit/timeline/collection.cuh>
#include <xpool/devkit/timeline/resource.hpp>
#include <xpool/ffnagent/runtime.cuh>
#include <xpool/utils/checked.hpp>
#include <xpool/utils/cuda/graph.hpp>
#include <xpool/utils/time.cuh>

namespace xpool::devkit::timeline {
namespace {

struct ActiveContext {
  GraphContextRef ref{};
  cudaStream_t stream = nullptr;
};
thread_local ActiveContext active;

struct NativeGraphSite {
  BufferView source;
  std::uint64_t owner;
  std::uint64_t graph_template;
  std::uint64_t generation;
  std::uint64_t lane;
  std::int32_t pe;
};

XPOOL_KERNEL_FN void native_graph_boundary(NativeGraphSite site, std::uint64_t *identity,
                                           const xpool::ffnagent::LaneRuntimeState *state, bool begin) {
  // The parent activity and its selected compute branch own separate words.
  if (begin) {
    *identity = 0;
    if (detail::source(site.source).is_stopped())
      return;
    const auto sequence = detail::next_device_sequence(site.source.source_state->graph_executions);
    if (!sequence || sequence >= kDeviceGraphExecutionBase) {
      detail::source(site.source).stop_identity_exhausted();
      return;
    }
    *identity = kDeviceGraphExecutionBase + sequence;
  }
  if (!*identity)
    return;

  auto event = Event{
      .raw_time_ns = xpool::utils::time::now(),
      .clock_domain_id = site.source.source.clock_domain_id,
      .kind =
          static_cast<std::uint32_t>(begin ? EventKind::GraphDeviceActivityBegin : EventKind::GraphDeviceActivityEnd),
      .presence = static_cast<std::uint32_t>(Presence::Generation) | static_cast<std::uint32_t>(Presence::Pe) |
                  static_cast<std::uint32_t>(Presence::GraphExecution) |
                  static_cast<std::uint32_t>(Presence::GraphTemplate),
      .generation = site.generation,
      .graph_owner = site.owner,
      .graph_template = site.graph_template,
      .graph_execution = *identity,
      .role = static_cast<std::uint32_t>(EventRole::FfnAgent),
      .pe = site.pe,
      .data0 = static_cast<std::uint64_t>(state ? GraphMode::Replay : GraphMode::LaneService),
      .data1 = static_cast<std::uint64_t>(GraphPhase::NativeFfn),
      .data3 = *identity - kDeviceGraphExecutionBase,
  };
  // The selected child runs with the acquisition's immutable Invocation and Lease.
  if (state) {
    event.presence |= static_cast<std::uint32_t>(Presence::Invocation) | static_cast<std::uint32_t>(Presence::Lease);
    event.instance_index = state->execution.key.instance_index;
    event.invocation_sequence = state->execution.key.invocation_sequence;
    event.lane_index = site.lane;
    event.lease_sequence = state->execution.executor_lease_sequence;
  }
  const auto reserved = try_reserve_device(site.source);
  if (reserved.status == ReserveStatus::Reserved)
    commit_device(site.source, reserved.token, event);
}

XPOOL_KERNEL_FN void graph_boundary(GraphContextSlot *slot, GraphExecutionFact identity, GraphPhase phase,
                                    GraphMode mode, BufferView source, bool begin) {
  const auto generation = identity.execution;
  if (begin)
    *slot = {identity, generation};

  auto event = Event{
      .raw_time_ns = xpool::utils::time::now(),
      .clock_domain_id = source.source.clock_domain_id,
      .kind =
          static_cast<std::uint32_t>(begin ? EventKind::GraphDeviceActivityBegin : EventKind::GraphDeviceActivityEnd),
      .presence = static_cast<std::uint32_t>(Presence::GraphExecution) |
                  (identity.graph_template ? static_cast<std::uint32_t>(Presence::GraphTemplate) : 0U),
      .graph_owner = identity.owner,
      .graph_template = identity.graph_template,
      .graph_execution = kDeviceGraphExecutionBase + identity.execution,
      .role = static_cast<std::uint32_t>(EventRole::Instance),
      .data0 = static_cast<std::uint64_t>(mode),
      .data1 = static_cast<std::uint64_t>(phase),
      .data3 = generation,
  };
  const auto reserved = try_reserve_device(source);
  if (reserved.status == ReserveStatus::Reserved)
    commit_device(source, reserved.token, event);
  if (!begin)
    *slot = {};
}

class ContextPool final : public GraphContexts {
  enum class State { Free, Active, Pending, Uncertain };
  struct Slot {
    cudaEvent_t completed = nullptr;
    cudaStream_t stream = nullptr;
    GraphExecutionFact identity{};
    BufferView source{};
    GraphPhase phase{};
    GraphMode mode{};
    State state = State::Free;
  };

public:
  ContextPool(std::shared_ptr<MemoryBudget> host, std::shared_ptr<MemoryBudget> device, int ordinal,
              std::uint64_t producer, std::size_t capacity)
      : host_(std::move(host)), ordinal_(ordinal), producer_(producer), control_(*host_, MemoryKind::Control, producer),
        slots_(&control_), gate_charge_(host_->reserve(
                               MemoryKind::Control, xpool::utils::checked::prod(capacity, sizeof(*gates_)), producer)),
        device_(std::move(device)),
        device_charge_(device_->reserve(MemoryKind::Control,
                                        xpool::utils::checked::prod(capacity, sizeof(GraphContextSlot)), producer)) {
    slots_.resize(capacity);
  }

  void activate() override {
    const auto guard = c10::cuda::CUDAGuard{static_cast<c10::DeviceIndex>(ordinal_)};

    // Load the boundary kernel before its first submission can synchronize with pending work.
    auto attributes = cudaFuncAttributes{};
    check(cudaFuncGetAttributes(&attributes, graph_boundary), "load Graph Device activity kernel");

    for (auto &slot : slots_)
      check(cudaEventCreateWithFlags(&slot.completed, cudaEventDisableTiming), "create Context completion event");
    check(cudaMalloc(reinterpret_cast<void **>(&storage_), device_charge_.bytes()), "allocate Graph Context slots");
    check(cudaHostAlloc(reinterpret_cast<void **>(&gates_), gate_charge_.bytes(), cudaHostAllocMapped),
          "allocate revocable Graph Context admission");
    check(cudaHostGetDevicePointer(reinterpret_cast<void **>(&device_gates_), gates_, 0),
          "map Graph Context admission on Device");
    for (auto index = std::size_t{0}; index < slots_.size(); ++index)
      gates_[index] = 0;
  }

  bool begin(std::uint64_t owner, std::uint64_t execution, std::uint64_t graph_template, GraphPhase phase,
             GraphMode mode, BufferView source) override {
    if (closing_ || !device_gates_ || active.ref.slot || !source.source_state || execution == 0 ||
        execution >= kDeviceGraphExecutionBase)
      return false;

    const auto guard = c10::cuda::CUDAGuard{static_cast<c10::DeviceIndex>(ordinal_)};
    const auto stream = at::cuda::getCurrentCUDAStream(ordinal_).stream();
    auto capture = cudaStreamCaptureStatusNone;
    check(cudaStreamIsCapturing(stream, &capture), "inspect Graph Context submission Stream");
    if (capture != cudaStreamCaptureStatusNone)
      return false;

    // Completion is polled without waiting on a production Stream.
    for (auto &slot : slots_) {
      if (slot.state == State::Pending) {
        const auto status = cudaEventQuery(slot.completed);
        if (status != cudaErrorNotReady) {
          slot.state = status == cudaSuccess ? State::Free : State::Uncertain;
          check(status, "query Graph Context completion");
        }
      }
      if (slot.state != State::Free)
        continue;

      const auto index = static_cast<std::size_t>(&slot - slots_.data());
      slot.stream = stream;
      slot.identity = {owner, execution, graph_template};
      slot.source = source;
      slot.phase = phase;
      slot.mode = mode;
      slot.state = State::Uncertain;
      launch(slot, index, true);
      slot.state = State::Active;
      set_gate(index, execution);
      active = {{storage_ + index, execution, device_gates_ + index}, stream};
      return true;
    }
    return false;
  }

  void end(std::uint64_t execution) override {
    if (active.ref.generation != execution || !active.ref.slot)
      return;
    const auto context = std::exchange(active, {});
    const auto index = static_cast<std::size_t>(context.ref.slot - storage_);
    auto &slot = slots_[index];
    slot.state = State::Uncertain;

    const auto guard = c10::cuda::CUDAGuard{static_cast<c10::DeviceIndex>(ordinal_)};
    launch(slot, index, false);
    check(cudaEventRecord(slot.completed, slot.stream), "record Graph Context completion");
    slot.state = State::Pending;
  }

  void cancel(std::uint64_t execution) noexcept override {
    if (active.ref.slot && active.ref.generation == execution)
      set_gate(static_cast<std::size_t>(active.ref.slot - storage_), 0);
  }

  bool drained() override {
    closing_ = true;
    const auto guard = c10::cuda::CUDAGuard{static_cast<c10::DeviceIndex>(ordinal_)};
    for (auto &slot : slots_) {
      if (slot.state == State::Active)
        return false;
      if (slot.state == State::Free)
        continue;

      // A failed marker or completion record leaves the whole Stream as the
      // only available proof. Preserve ownership on an inconclusive query.
      const auto status = slot.state == State::Pending ? cudaEventQuery(slot.completed) : cudaStreamQuery(slot.stream);
      if (status == cudaErrorNotReady)
        return false;
      check(status, "query Graph Context before retirement");
      slot.state = State::Free;
    }
    return true;
  }

  void retire() override {
    const auto guard = c10::cuda::CUDAGuard{static_cast<c10::DeviceIndex>(ordinal_)};
    if (storage_) {
      check(cudaFree(storage_), "free Graph Context slots");
      storage_ = nullptr;
    }
    if (gates_) {
      check(cudaFreeHost(gates_), "free Graph Context admission");
      gates_ = nullptr;
      device_gates_ = nullptr;
    }
    for (auto &slot : slots_) {
      if (slot.completed) {
        check(cudaEventDestroy(slot.completed), "destroy Graph Context completion event");
        slot.completed = nullptr;
      }
    }
  }

private:
  void set_gate(std::size_t index, std::uint64_t generation) noexcept {
    cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>{gates_[index]}.store(generation,
                                                                                    cuda::memory_order_release);
  }

  void check(cudaError_t status, const char *operation) const {
    if (status != cudaSuccess)
      throw CollectionError(CollectionErrorCode::Transfer, producer_, operation, std::nullopt,
                            cudaGetErrorString(status));
  }

  void launch(const Slot &slot, std::size_t index, bool begin) const {
    auto *address = storage_ + index;
    auto identity = slot.identity;
    auto phase = slot.phase;
    auto mode = slot.mode;
    auto source = slot.source;
    void *arguments[] = {&address, &identity, &phase, &mode, &source, &begin};
    check(cudaLaunchKernel(reinterpret_cast<const void *>(graph_boundary), dim3{1}, dim3{1}, arguments, 0, slot.stream),
          begin ? "enqueue Graph Device activity begin" : "enqueue Graph Device activity end");
  }

  std::shared_ptr<MemoryBudget> host_;
  int ordinal_;
  std::uint64_t producer_;
  BudgetMemoryResource control_;
  std::pmr::vector<Slot> slots_;
  MemoryBudget::Reservation gate_charge_;
  std::shared_ptr<MemoryBudget> device_;
  MemoryBudget::Reservation device_charge_;
  GraphContextSlot *storage_ = nullptr;
  std::uint64_t *gates_ = nullptr;
  std::uint64_t *device_gates_ = nullptr;
  bool closing_ = false;
};
} // namespace

void insert_native_graph_activity(const xpool::hooks::FfnLaneGraphBuildPostEvent::Context &lane, BufferView source,
                                  NativeGraphActivity *activity, std::uint64_t owner, std::uint64_t generation,
                                  std::int32_t pe, std::uint64_t lane_template,
                                  std::span<const std::uint64_t> compute_templates,
                                  std::pmr::memory_resource *scratch) {
  namespace graph = xpool::utils::cuda::graph;
  auto inserted = std::pmr::vector<cudaGraphNode_t>{scratch};
  inserted.reserve(xpool::utils::checked::prod(xpool::utils::checked::sum(compute_templates.size(), std::size_t{1}),
                                               std::size_t{2}));
  auto site = NativeGraphSite{source, owner, lane_template, generation, lane.executor_lane_index, pe};
  const auto insert_boundary = [&](cudaGraph_t target, cudaGraphNode_t predecessor, std::uint64_t *identity,
                                   const xpool::ffnagent::LaneRuntimeState *state, bool begin) {
    const auto dependencies = predecessor ? std::span{&predecessor, std::size_t{1}} : std::span<cudaGraphNode_t>{};
    void *arguments[] = {&site, &identity, &state, &begin};
    const auto node = graph::add_kernel_node(target, reinterpret_cast<const void *>(native_graph_boundary), dim3{1},
                                             dim3{1}, 0, arguments, dependencies);
    inserted.push_back(node);
    return node;
  };

  try {
    // Place the long-lived activity around the resident loop, and use each
    // actual SWITCH body to surround only the selected Primary Graph.
    const auto service = insert_boundary(lane.graph, lane.activation, &activity->service, nullptr, true);
    graph::add_dependency(lane.graph, service, lane.service_loop);
    insert_boundary(lane.graph, lane.service_loop, &activity->service, nullptr, false);

    const auto bodies = graph::conditional_bodies(lane.compute_switch);
    TORCH_CHECK(compute_templates.size() <= bodies.size(), "xpool missing Native Graph compute bodies");
    for (auto index = std::size_t{0}; index < compute_templates.size(); ++index) {
      const auto body = bodies[index];
      const auto nodes = graph::nodes(body);
      TORCH_CHECK(nodes.size() == 1 && graph::node_type(nodes.front()) == cudaGraphNodeTypeGraph,
                  "xpool expected one Primary Graph in the Native compute body");
      site.graph_template = compute_templates[index];
      const auto child = nodes.front();
      const auto begin = insert_boundary(body, nullptr, &activity->compute, lane.state, true);
      graph::add_dependency(body, begin, child);
      insert_boundary(body, child, &activity->compute, lane.state, false);
    }
  } catch (...) {
    // The original production edges remain in place throughout installation.
    for (auto index = inserted.size(); index > 0; --index)
      C10_CUDA_CHECK(cudaGraphDestroyNode(inserted[index - 1]));
    throw;
  }
}

std::shared_ptr<GraphContexts> prepare_graph_contexts(std::shared_ptr<MemoryBudget> host,
                                                      std::shared_ptr<MemoryBudget> device, int ordinal,
                                                      std::uint64_t producer, std::size_t capacity) {
  return make_budgeted_shared<ContextPool>(host, MemoryKind::Control, producer, host, std::move(device), ordinal,
                                           producer, capacity);
}

GraphContextRef current_graph_context(cudaStream_t stream) noexcept {
  return active.stream == stream ? active.ref : GraphContextRef{};
}
} // namespace xpool::devkit::timeline
