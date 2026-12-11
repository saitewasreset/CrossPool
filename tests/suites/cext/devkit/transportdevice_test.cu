#include <array>
#include <atomic>
#include <thread>

#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <xpool/devkit/timeline/attachments.hpp>
#include <xpool/devkit/timeline/graphcontext.hpp>
#include <xpool/devkit/timeline/resource.hpp>
#include <xpool/devkit/timeline/transportrecording.cuh>
#include <xpool/ffnagent/runtime.cuh>
#include <xpool/utils/cuda/graph.hpp>

namespace timeline = xpool::devkit::timeline;

namespace {
struct RecordingState {
  timeline::Event events[8]{};
  timeline::SlotControl slots[8]{};
  timeline::SlotPoolState pool{};
  timeline::DeviceSourceState source{};
  timeline::TransportRecordingEndpoint endpoint{};
  timeline::GraphExecutionFact resolved[3]{};
  timeline::NativeGraphActivity native_activity{};
  xpool::ffnagent::LaneRuntimeState lane{};
  std::uint32_t branch = 0;
};

XPOOL_KERNEL_FN void resolve_graph_context(timeline::GraphContextRef ref, timeline::GraphExecutionFact *result) {
  *result = ref.resolve();
}

XPOOL_KERNEL_FN void select_native_compute(cudaGraphConditionalHandle handle, const std::uint32_t *branch) {
  cudaGraphSetConditional(handle, *branch);
}

// This callback waits on Host state only. Releasing it before teardown also
// makes GPU progress independent of whether a test assertion succeeds.
class StreamBarrier {
public:
  explicit StreamBarrier(cudaStream_t stream) : stream_(stream) {}
  ~StreamBarrier() {
    release();
    EXPECT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
  }

  static void CUDART_CB wait(void *argument) {
    auto &barrier = *static_cast<StreamBarrier *>(argument);
    while (!barrier.released_.load(std::memory_order_acquire))
      std::this_thread::yield();
  }

  void release() noexcept { released_.store(true, std::memory_order_release); }

private:
  std::atomic<bool> released_{false};
  cudaStream_t stream_;
};

XPOOL_KERNEL_FN void record_boundaries(RecordingState *state) {
  const auto buffer = timeline::BufferView{.source = {.producer = 3, .clock_domain_id = 2},
                                           .events = state->events,
                                           .slots = state->slots,
                                           .pool_state = &state->pool,
                                           .source_state = &state->source,
                                           .capacity = 8};
  const auto view = timeline::TransportRecordingView{buffer, &state->endpoint, 1};
  const auto operation = xpool::transport::OperationFact{.sequence = 1,
                                                         .status = xpool::transport::OperationStatus::Available,
                                                         .endpoint_owner = 2,
                                                         .endpoint_sequence = 1,
                                                         .generation = 1};
  const auto request =
      xpool::transport::RequestMetadata{.layer_ordinal = 0,
                                        .forward_mode = xpool::ffn::ForwardMode::Decode,
                                        .output_requirement = xpool::ffn::OutputRequirement::PerRankComplete,
                                        .dp_row_layout = xpool::ffn::DpRowLayout::None};
  using Kind = xpool::hooks::TransportProtocolEventKind;
  constexpr Kind boundaries[] = {Kind::RequestStagingStarted, Kind::ResultObserved, Kind::OutputCopied, Kind::Closed};
  for (const auto boundary : boundaries) {
    timeline::record_transport_event(
        view, state->endpoint, boundary, operation, &request, 2,
        boundary == Kind::Closed ? xpool::ffn::ResultCode::Shutdown : xpool::ffn::ResultCode::Ok, 0);
  }
}

XPOOL_KERNEL_FN void record_acknowledgement_after_reuse(RecordingState *state) {
  const auto buffer = timeline::BufferView{.source = {.producer = 3, .clock_domain_id = 2},
                                           .events = state->events,
                                           .slots = state->slots,
                                           .pool_state = &state->pool,
                                           .source_state = &state->source,
                                           .capacity = 8};
  const auto view = timeline::TransportRecordingView{buffer, &state->endpoint, 1};
  const auto first = xpool::transport::OperationFact{.sequence = 1,
                                                     .status = xpool::transport::OperationStatus::Available,
                                                     .endpoint_owner = 2,
                                                     .endpoint_sequence = 1,
                                                     .generation = 1};
  auto next = first;
  ++next.sequence;
  const auto request =
      xpool::transport::RequestMetadata{.layer_ordinal = 1,
                                        .forward_mode = xpool::ffn::ForwardMode::Decode,
                                        .output_requirement = xpool::ffn::OutputRequirement::PerRankComplete,
                                        .dp_row_layout = xpool::ffn::DpRowLayout::None};
  auto next_request = request;
  ++next_request.layer_ordinal;

  using Kind = xpool::hooks::TransportProtocolEventKind;
  constexpr auto ok = xpool::ffn::ResultCode::Ok;
  timeline::record_transport_event(view, state->endpoint, Kind::RequestStagingStarted, first, &request, 2, ok, 0);
  timeline::record_transport_event(view, state->endpoint, Kind::ResultObserved, first, nullptr, 0, ok, 1);

  // Force the boundary ordering that a Claim on a second Stream can produce.
  timeline::record_transport_event(view, state->endpoint, Kind::RequestStagingStarted, next, &next_request, 3, ok, 2);
  timeline::record_transport_event(view, state->endpoint, Kind::ResultAcknowledged, first, &request, 2, ok, 3);
  timeline::record_transport_event(view, state->endpoint, Kind::RequestPublished, next, nullptr, 0, ok, 4);
}

class TransportDeviceRecordingTest : public ::testing::Test {
protected:
  void SetUp() override {
    auto count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status != cudaSuccess || count == 0)
      GTEST_SKIP() << "device is not available: " << cudaGetErrorString(status);
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    ASSERT_EQ(cudaMallocManaged(reinterpret_cast<void **>(&state_), sizeof(RecordingState)), cudaSuccess);
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), cudaSuccess);
    *state_ = RecordingState{};
    state_->endpoint = {.endpoint_owner = 2, .endpoint_sequence = 1, .generation = 1, .role = 1};
  }
  void TearDown() override {
    if (state_) {
      EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_EQ(cudaFree(state_), cudaSuccess);
    }
    if (stream_)
      EXPECT_EQ(cudaStreamDestroy(stream_), cudaSuccess);
  }
  RecordingState *state_ = nullptr;
  cudaStream_t stream_ = nullptr;
};
} // namespace

TEST_F(TransportDeviceRecordingTest, ContextReuseRequiresCompletionAndRejectsTheOldGeneration) {
  constexpr auto budget = std::size_t{64} << 10;
  const auto host = std::make_shared<timeline::MemoryBudget>(budget);
  const auto device = std::make_shared<timeline::MemoryBudget>(budget);
  const auto contexts = timeline::prepare_graph_contexts(host, device, 0, 3, 1);
  contexts->activate();
  const auto source = timeline::BufferView{.source = {.producer = 3, .clock_domain_id = 2},
                                           .events = state_->events,
                                           .slots = state_->slots,
                                           .pool_state = &state_->pool,
                                           .source_state = &state_->source,
                                           .capacity = std::size(state_->events)};
  const auto phase = timeline::GraphPhase::Decode;
  const auto mode = timeline::GraphMode::Replay;
  const auto begin = [&](std::uint64_t execution) { return contexts->begin(2, execution, 5, phase, mode, source); };
  auto barrier = StreamBarrier{stream_};
  auto first = timeline::GraphContextRef{};
  {
    const auto guard = c10::cuda::CUDAStreamGuard{c10::cuda::getStreamFromExternal(stream_, 0)};
    // Load the probe before the callback can block CUDA context synchronization.
    auto attributes = cudaFuncAttributes{};
    ASSERT_EQ(cudaFuncGetAttributes(&attributes, resolve_graph_context), cudaSuccess);
    ASSERT_EQ(cudaLaunchHostFunc(stream_, StreamBarrier::wait, &barrier), cudaSuccess);
    EXPECT_TRUE(begin(1));
    first = timeline::current_graph_context(stream_);
    resolve_graph_context<<<1, 1, 0, stream_>>>(first, &state_->resolved[0]);
    contexts->end(1);
  }
  // The first context is pending behind the barrier. A different Stream
  // observes exhaustion even though the first Host call has already returned.
  const auto guard = c10::cuda::CUDAStreamGuard{c10::cuda::getDefaultCUDAStream(0)};
  EXPECT_FALSE(begin(2));
  EXPECT_EQ(timeline::current_graph_context(nullptr).slot, nullptr);
  barrier.release();
  ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
  ASSERT_TRUE(begin(3));
  const auto current_stream = guard.current_stream().stream();
  const auto third = timeline::current_graph_context(current_stream);
  EXPECT_EQ(first.slot, third.slot);
  resolve_graph_context<<<1, 1, 0, current_stream>>>(first, &state_->resolved[1]);
  resolve_graph_context<<<1, 1, 0, current_stream>>>(third, &state_->resolved[2]);
  contexts->end(3);
  ASSERT_EQ(cudaStreamSynchronize(current_stream), cudaSuccess);
  contexts->retire();

  EXPECT_EQ(state_->resolved[0].execution, 1);
  EXPECT_EQ(state_->resolved[1].execution, 0);
  EXPECT_EQ(state_->resolved[2].execution, 3);
  auto activities = std::array<std::uint64_t, 4>{};
  for (const auto &event : state_->events) {
    if (event.event_sequence > 0 && event.event_sequence <= activities.size()) {
      EXPECT_NO_THROW(event.validate(3, 2));
      activities[event.event_sequence - 1] = event.graph_execution;
    }
  }
  EXPECT_EQ(activities, (std::array{timeline::kDeviceGraphExecutionBase + 1, timeline::kDeviceGraphExecutionBase + 1,
                                    timeline::kDeviceGraphExecutionBase + 3, timeline::kDeviceGraphExecutionBase + 3}));
}

TEST_F(TransportDeviceRecordingTest, NativeActivityUsesActualComputeBranchAndLease) {
  namespace graph = xpool::utils::cuda::graph;
  auto resident = cudaGraph_t{};
  auto executable = cudaGraphExec_t{};
  auto primary = cudaGraph_t{};
  graph::create(resident);
  graph::create(primary);
  static_cast<void>(graph::add_empty_node(primary));

  auto selector = graph::create_conditional_handle(resident);
  auto *branch = &state_->branch;
  void *arguments[] = {&selector, &branch};
  const auto activation = graph::add_kernel_node(resident, reinterpret_cast<const void *>(select_native_compute),
                                                 dim3{1}, dim3{1}, 0, arguments);
  const auto compute = graph::add_switch_node(resident, selector, 2);
  graph::add_dependency(resident, activation, compute);
  for (const auto body : graph::conditional_bodies(compute))
    static_cast<void>(graph::embed_child_graph(body, primary));
  EXPECT_EQ(cudaGraphDestroy(primary), cudaSuccess);

  const auto context = xpool::hooks::FfnLaneGraphBuildPostEvent::Context{.executor_lane_index = 2,
                                                                         .executor_lane_count = 3,
                                                                         .graph = resident,
                                                                         .compute_switch = compute,
                                                                         .delivery_switch = nullptr,
                                                                         .service_loop = compute,
                                                                         .activation = activation,
                                                                         .state = &state_->lane};
  const auto source = timeline::BufferView{.source = {.producer = 3, .clock_domain_id = 2},
                                           .events = state_->events,
                                           .slots = state_->slots,
                                           .pool_state = &state_->pool,
                                           .source_state = &state_->source,
                                           .capacity = std::size(state_->events)};
  constexpr auto templates = std::array<std::uint64_t, 2>{6, 7};
  timeline::insert_native_graph_activity(context, source, &state_->native_activity, 2, 5, 4, 8, templates,
                                         std::pmr::get_default_resource());
  graph::instantiate(executable, resident);
  for (auto index = std::uint32_t{0}; index < templates.size(); ++index) {
    state_->branch = index;
    state_->lane.execution.key = {.instance_index = 1, .invocation_sequence = 10 + index};
    state_->lane.execution.executor_lease_sequence = 20 + index;
    EXPECT_EQ(cudaGraphLaunch(executable, stream_), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
  }
  EXPECT_EQ(cudaGraphExecDestroy(executable), cudaSuccess);
  EXPECT_EQ(cudaGraphDestroy(resident), cudaSuccess);

  auto ordered = std::array<timeline::Event, 8>{};
  for (const auto &event : state_->events) {
    ASSERT_GT(event.event_sequence, 0U);
    ASSERT_LE(event.event_sequence, ordered.size());
    EXPECT_NO_THROW(event.validate(3, 2));
    ordered[event.event_sequence - 1] = event;
  }
  for (auto index = std::size_t{0}; index < templates.size(); ++index) {
    const auto offset = index * 4;
    const auto &service_begin = ordered[offset];
    const auto &begin = ordered[offset + 1];
    const auto &end = ordered[offset + 2];
    const auto &service_end = ordered[offset + 3];
    EXPECT_EQ(service_begin.graph_template, 8U);
    EXPECT_EQ(service_begin.data0, static_cast<std::uint64_t>(timeline::GraphMode::LaneService));
    EXPECT_EQ(service_end.graph_execution, service_begin.graph_execution);
    EXPECT_EQ(begin.kind, static_cast<std::uint32_t>(timeline::EventKind::GraphDeviceActivityBegin));
    EXPECT_EQ(end.kind, static_cast<std::uint32_t>(timeline::EventKind::GraphDeviceActivityEnd));
    EXPECT_EQ(begin.graph_template, templates[index]);
    EXPECT_EQ(begin.invocation_sequence, 10 + index);
    EXPECT_EQ(begin.lease_sequence, 20 + index);
    EXPECT_EQ(begin.lane_index, 2U);
    EXPECT_EQ(begin.pe, 4);
    EXPECT_EQ(end.graph_execution, begin.graph_execution);
    EXPECT_NE(begin.graph_execution, service_begin.graph_execution);
  }
  EXPECT_NE(ordered[1].graph_execution, ordered[5].graph_execution);
}

TEST_F(TransportDeviceRecordingTest, CommitsActualShutdownWithoutChangingEarlierSuccess) {
  record_boundaries<<<1, 1, 0, stream_>>>(state_);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);
  auto kinds = std::array<bool, 4>{};
  for (const auto &event : state_->events) {
    if (event.event_sequence == 0)
      continue;
    EXPECT_NO_THROW(event.validate(3, 2));
    EXPECT_EQ(event.raw_time_ns, 0);
    switch (event.kind) {
    case 100:
      kinds[0] = true;
      EXPECT_EQ(event.presence & (1U << 15), 0U);
      break;
    case 107:
      kinds[1] = true;
      EXPECT_EQ(event.result_code, 0U);
      break;
    case 108:
      kinds[2] = true;
      EXPECT_EQ(event.result_code, 0U);
      break;
    case 110:
      kinds[3] = true;
      EXPECT_EQ(event.result_code, 1U);
      break;
    default:
      FAIL() << "unexpected Transport boundary " << event.kind;
    }
  }
  EXPECT_EQ(kinds, (std::array{true, true, true, true}));
  EXPECT_EQ(state_->endpoint.diagnostics, 0U);
}

TEST_F(TransportDeviceRecordingTest, AcknowledgementAfterNextClaimPreservesBothOperations) {
  record_acknowledgement_after_reuse<<<1, 1, 0, stream_>>>(state_);
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  ASSERT_EQ(cudaStreamSynchronize(stream_), cudaSuccess);

  const auto acknowledgement = static_cast<std::uint32_t>(timeline::EventKind::ResultAcknowledged);
  const auto published = static_cast<std::uint32_t>(timeline::EventKind::RequestPublished);
  auto acknowledged = false;
  auto next_published = false;
  for (const auto &event : state_->events) {
    if (event.kind == acknowledgement) {
      EXPECT_EQ(event.operation_sequence, 1U);
      EXPECT_EQ(event.layer_ordinal, 1U);
      EXPECT_EQ(event.payload_rows, 2U);
      acknowledged = true;
    } else if (event.kind == published) {
      EXPECT_EQ(event.operation_sequence, 2U);
      EXPECT_EQ(event.layer_ordinal, 2U);
      EXPECT_EQ(event.payload_rows, 3U);
      next_published = true;
    }
  }
  EXPECT_TRUE(acknowledged);
  EXPECT_TRUE(next_published);
  EXPECT_EQ(state_->endpoint.diagnostics, 0U);
}
