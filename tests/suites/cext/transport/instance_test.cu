#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>

#include <ATen/ATen.h>
#include <cuda/atomic>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <xpool/debug/options.hpp>
#include <xpool/devkit/timeline/resource.hpp>
#include <xpool/ffn.hpp>
#include <xpool/macros.hpp>
#include <xpool/transport/arena.cuh>
#include <xpool/transport/instance.hpp>
#include <xpool/utils/cuda/graph.hpp>

namespace {

::testing::AssertionResult cuda_succeeded(cudaError_t error) {
  if (error == cudaSuccess) {
    return ::testing::AssertionSuccess();
  }
  return ::testing::AssertionFailure() << cudaGetErrorString(error);
}

class InstanceTransportCudaTest : public ::testing::Test {
protected:
  void SetUp() override {
    auto device_count = int{0};
    const auto error = cudaGetDeviceCount(&device_count);
    if (error != cudaSuccess || device_count == 0) {
      GTEST_SKIP() << "device is not available: " << cudaGetErrorString(error);
    }
    ASSERT_TRUE(cuda_succeeded(cudaSetDevice(0)));

    auto debug_options = xpool::debug::Options{};
    debug_options.transport_observer = {true};
    xpool::debug::configure(debug_options, 0);

    const auto layout = xpool::transport::ArenaLayout::create(0, 0, 0, 1, 0, 1, 2, 2, c10::ScalarType::Half);
    arena_ = xpool::transport::Arena::create(0, layout);
    ASSERT_TRUE(cuda_succeeded(cudaStreamCreateWithFlags(&request_stream_, cudaStreamNonBlocking)));

    const auto options = at::TensorOptions{}.device(at::kCUDA).dtype(at::kHalf);
    hidden_states_ = at::tensor({1.0F, 3.0F, 2.0F, 4.0F}).to(options).reshape({2, 2});
    output_ = at::empty_like(hidden_states_);
  }

  void TearDown() override {
    if (request_stream_ != nullptr) {
      EXPECT_TRUE(cuda_succeeded(cudaStreamDestroy(request_stream_)));
    }
    if (arena_) {
      EXPECT_NO_THROW(arena_.destroy());
    }
  }

  void enqueue_request() {
    const auto dp_rank_payload_rows = std::optional<at::Tensor>{};
    const auto request_metadata = xpool::transport::RequestMetadata{
        .layer_ordinal = 0,
        .forward_mode = xpool::ffn::ForwardMode::Decode,
        .output_requirement = xpool::ffn::OutputRequirement::PerRankComplete,
        .dp_row_layout = xpool::ffn::DpRowLayout::None,
    };
    xpool::transport::launch_request_kernel(xpool::transport::Request{request_stream_, arena_.view(), hidden_states_,
                                                                      dp_rank_payload_rows, output_, request_metadata});
    ASSERT_TRUE(cuda_succeeded(cudaGetLastError()));
  }

  cudaStream_t request_stream_ = nullptr;
  xpool::transport::Arena arena_;
  at::Tensor hidden_states_;
  at::Tensor output_;
};

XPOOL_KERNEL_FN void publish_shutdown(xpool::transport::ArenaView arena) {
  cuda::atomic_ref{arena.state().shutdown}.store(std::uint32_t{1}, cuda::memory_order_release);
}

XPOOL_KERNEL_FN void publish_generation_failure(xpool::transport::ArenaView arena) {
  arena.publish_generation_failure(xpool::ffn::ResultCode::ProtocolMismatch);
}

} // namespace

TEST_F(InstanceTransportCudaTest, RejectsBeforeStagingAfterShutdown) {
  publish_shutdown<<<1, 1, 0, request_stream_>>>(arena_.view());
  ASSERT_TRUE(cuda_succeeded(cudaGetLastError()));

  ASSERT_NO_FATAL_FAILURE(enqueue_request());
  ASSERT_TRUE(cuda_succeeded(cudaStreamSynchronize(request_stream_)));

  const auto output_cpu = output_.to(at::kFloat).cpu();
  const auto *values = output_cpu.const_data_ptr<float>();
  for (auto index = std::size_t{0}; index < 4; ++index) {
    EXPECT_TRUE(std::isnan(values[index]));
  }
}

TEST_F(InstanceTransportCudaTest, RejectsBeforeStagingAfterCanonicalGenerationFailure) {
  publish_generation_failure<<<1, 1, 0, request_stream_>>>(arena_.view());
  ASSERT_TRUE(cuda_succeeded(cudaGetLastError()));

  ASSERT_NO_FATAL_FAILURE(enqueue_request());
  ASSERT_TRUE(cuda_succeeded(cudaStreamSynchronize(request_stream_)));

  const auto output_cpu = output_.to(at::kFloat).cpu();
  const auto *values = output_cpu.const_data_ptr<float>();
  for (auto index = std::size_t{0}; index < 4; ++index) {
    EXPECT_TRUE(std::isnan(values[index]));
  }
  EXPECT_EQ(arena_.mailbox_status(), xpool::transport::MailboxStatus::Dormant);
  EXPECT_EQ(arena_.read_generation_failure(), xpool::ffn::ResultCode::ProtocolMismatch);
}

TEST_F(InstanceTransportCudaTest, CapturedTransportAcceptsFreshContextWithoutChangingRequestArguments) {
  namespace graph = xpool::utils::cuda::graph;
  namespace timeline = xpool::devkit::timeline;
  auto raw = cudaGraph_t{};
  auto executable = cudaGraphExec_t{};
  ASSERT_TRUE(cuda_succeeded(cudaStreamBeginCapture(request_stream_, cudaStreamCaptureModeThreadLocal)));
  ASSERT_NO_FATAL_FAILURE(enqueue_request());
  ASSERT_TRUE(cuda_succeeded(cudaStreamEndCapture(request_stream_, &raw)));
  graph::instantiate(executable, raw);
  const auto nodes = graph::nodes(raw);
  ASSERT_EQ(nodes.size(), 1U);
  const auto node = nodes.front();
  const auto baseline = graph::KernelNodeParameters::read(node);
  const auto original = baseline.arguments();
  auto budget = timeline::MemoryBudget{1 << 16};
  auto *slot = static_cast<timeline::GraphContextSlot *>(nullptr);
  ASSERT_TRUE(cuda_succeeded(cudaMalloc(&slot, sizeof(*slot))));

  for (const auto generation : {std::uint64_t{4}, std::uint64_t{9}}) {
    const auto binding = timeline::GraphContextRef{slot, generation, nullptr};
    // The original-node handles support direct executable updates as well as
    // raw Graph updates used by the deduplicated Replay path.
    EXPECT_TRUE(xpool::transport::bind_graph_transport_context(raw, executable, binding, budget));
    EXPECT_TRUE(xpool::transport::bind_graph_transport_context(raw, nullptr, binding, budget));
    const auto updated = graph::KernelNodeParameters::read(node);
    const auto arguments = updated.arguments();
    ASSERT_EQ(arguments.size(), original.size());
    ASSERT_EQ(arguments.back().bytes.size(), sizeof(binding));
    for (auto index = std::size_t{0}; index + 1 < arguments.size(); ++index)
      EXPECT_EQ(arguments[index].bytes, original[index].bytes);
    auto captured = timeline::GraphContextRef{};
    std::memcpy(&captured, arguments.back().bytes.data(), sizeof(captured));
    EXPECT_EQ(captured.generation, generation);
    EXPECT_EQ(captured.slot, slot);
  }
  EXPECT_TRUE(xpool::transport::bind_graph_transport_context(raw, executable, {}, budget));
  EXPECT_TRUE(cuda_succeeded(cudaGraphExecDestroy(executable)));
  EXPECT_TRUE(cuda_succeeded(cudaGraphDestroy(raw)));
  EXPECT_TRUE(cuda_succeeded(cudaFree(slot)));
}
