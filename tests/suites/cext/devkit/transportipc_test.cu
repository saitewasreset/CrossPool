#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <type_traits>

#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <xpool/transport/arena.cuh>
#include <xpool/transport/protocol.cuh>

namespace transport = xpool::transport;
namespace timeline = xpool::devkit::timeline;

namespace {
constexpr auto kGeneration = std::uint64_t{9};
constexpr auto kAtnAgent = std::uint64_t{42};
constexpr auto kInstance = std::uint64_t{43};
constexpr auto kOperations = 3U;

struct ArenaExport {
  transport::ArenaHandle arena;
  transport::ObservationRegion observation;
};
static_assert(std::is_trivially_copyable_v<ArenaExport>);

auto make_pool(std::uint64_t producer) {
  constexpr auto budget = std::size_t{1} << 20;
  return transport::ObservationPool::create(
      std::make_shared<timeline::MemoryBudget>(budget), std::make_shared<timeline::MemoryBudget>(budget),
      {.run_id = {std::byte{1}}, .producer = producer, .clock_domain_id = producer}, 0, 1);
}

XPOOL_KERNEL_FN void open_mailbox(transport::ArenaView arena) { arena.mailbox().open(); }

XPOOL_KERNEL_FN void claim_and_publish(transport::ArenaView arena, transport::ObservationView observation,
                                       transport::OperationFact *out) {
  auto &mailbox = arena.mailbox();
  if (mailbox.try_begin_staging()) {
    *out = observation.claim();
    mailbox.payload_rows = 1;
    mailbox.request = {.layer_ordinal = 0,
                       .forward_mode = xpool::ffn::ForwardMode::Decode,
                       .output_requirement = xpool::ffn::OutputRequirement::PerRankComplete,
                       .dp_row_layout = xpool::ffn::DpRowLayout::None};
    mailbox.publish_request();
  }
}

XPOOL_KERNEL_FN void observe_and_complete(transport::ArenaView arena, transport::ObservationView observation,
                                          transport::OperationFact *out) {
  auto &mailbox = arena.mailbox();
  if (mailbox.observe() == transport::MailboxStatus::Published) {
    *out = observation.observe();
    mailbox.publish_result(xpool::ffn::ResultCode::Ok);
  }
}

XPOOL_KERNEL_FN void acknowledge(transport::ArenaView arena) {
  auto &mailbox = arena.mailbox();
  if (mailbox.observe() == transport::MailboxStatus::Evaluated)
    mailbox.acknowledge();
}

class Channels {
public:
  ~Channels() {
    for (auto &fd : fds)
      close(fd);
    if (child > 0) {
      while (::waitpid(child, nullptr, 0) < 0 && errno == EINTR) {
      }
    }
  }

  static void close(int &fd) {
    if (fd >= 0) {
      EXPECT_EQ(::close(fd), 0);
      fd = -1;
    }
  }

  std::array<int, 2> fds{-1, -1};
  pid_t child = -1;
};
} // namespace

TEST(TransportObservationIpcTest, DISABLED_Importer) {
  auto exported = ArenaExport{};
  ASSERT_EQ(::recv(STDIN_FILENO, &exported, sizeof(exported), MSG_WAITALL), sizeof(exported));
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  auto arena = transport::Arena{};
  arena.open(exported.arena, make_pool(kInstance), exported.observation, kGeneration, kAtnAgent);
  auto *out = static_cast<transport::OperationFact *>(nullptr);
  ASSERT_EQ(cudaMallocManaged(&out, sizeof(*out)), cudaSuccess);
  for (auto index = 0U; index < kOperations; ++index) {
    *out = {};
    claim_and_publish<<<1, 1, 0, nullptr>>>(arena.view(), arena.observation_view(), out);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(::send(STDIN_FILENO, out, sizeof(*out), MSG_NOSIGNAL), sizeof(*out));
    auto evaluation = char{};
    ASSERT_EQ(::recv(STDIN_FILENO, &evaluation, sizeof(evaluation), MSG_WAITALL), sizeof(evaluation));
    acknowledge<<<1, 1, 0, nullptr>>>(arena.view());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  }
  arena.destroy(true);
  ASSERT_EQ(cudaFree(out), cudaSuccess);
}

TEST(TransportObservationIpcTest, RetainsIdentityAcrossProcessesAndIsolatesRecreatedEndpoint) {
  auto device_count = 0;
  const auto status = cudaGetDeviceCount(&device_count);
  if (status != cudaSuccess || device_count == 0)
    GTEST_SKIP() << "device is not available: " << cudaGetErrorString(status);
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  const auto pool = make_pool(kAtnAgent);
  const auto layout = transport::ArenaLayout::create(0, 0, 0, 1, 0, 1, 1, 2, c10::ScalarType::Half);
  auto *observed = static_cast<transport::OperationFact *>(nullptr);
  ASSERT_EQ(cudaMallocManaged(&observed, sizeof(*observed)), cudaSuccess);

  for (auto endpoint = std::uint64_t{1}; endpoint <= 2; ++endpoint) {
    auto arena = transport::Arena{};
    arena.allocate(0, layout, pool, kGeneration);
    const auto descriptor = arena.observation_region();
    ASSERT_TRUE(descriptor.has_value());
    ASSERT_EQ(descriptor->endpoint_sequence, endpoint);
    const auto exported = ArenaExport{arena.handle(), *descriptor};
    open_mailbox<<<1, 1, 0, nullptr>>>(arena.view());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    // A fresh executable imports both production IPC handles on its own CUDA
    // context. The socket orders the test observations and proves peer detach.
    auto channels = Channels{};
    ASSERT_EQ(::socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, channels.fds.data()), 0) << std::strerror(errno);
    auto actions = posix_spawn_file_actions_t{};
    ASSERT_EQ(::posix_spawn_file_actions_init(&actions), 0);
    const auto setup = ::posix_spawn_file_actions_adddup2(&actions, channels.fds[1], STDIN_FILENO);
    auto command = std::to_array("/proc/self/exe");
    auto run_disabled = std::to_array("--gtest_also_run_disabled_tests");
    auto select = std::to_array("--gtest_filter=TransportObservationIpcTest.DISABLED_Importer");
    char *arguments[] = {command.data(), run_disabled.data(), select.data(), nullptr};
    const auto spawned =
        setup == 0 ? ::posix_spawn(&channels.child, command.data(), &actions, nullptr, arguments, environ) : setup;
    EXPECT_EQ(::posix_spawn_file_actions_destroy(&actions), 0);
    ASSERT_EQ(spawned, 0) << std::strerror(spawned);
    Channels::close(channels.fds[1]);
    const auto fd = channels.fds[0];
    ASSERT_EQ(::send(fd, &exported, sizeof(exported), MSG_NOSIGNAL), sizeof(exported));
    EXPECT_THROW(arena.destroy(true, false), c10::Error);

    for (auto sequence = std::uint64_t{1}; sequence <= kOperations; ++sequence) {
      auto claimed = transport::OperationFact{};
      ASSERT_EQ(::recv(fd, &claimed, sizeof(claimed), MSG_WAITALL), sizeof(claimed));
      *observed = {};
      observe_and_complete<<<1, 1, 0, nullptr>>>(arena.view(), arena.observation_view(), observed);
      ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
      EXPECT_EQ(claimed.status, transport::OperationStatus::Available);
      EXPECT_EQ(observed->status, claimed.status);
      EXPECT_EQ(observed->sequence, sequence);
      EXPECT_EQ(observed->sequence, claimed.sequence);
      EXPECT_EQ(observed->endpoint_owner, claimed.endpoint_owner);
      EXPECT_EQ(observed->endpoint_sequence, claimed.endpoint_sequence);
      EXPECT_EQ(observed->endpoint_sequence, endpoint);
      EXPECT_EQ(observed->generation, claimed.generation);
      const auto evaluated = char{1};
      ASSERT_EQ(::send(fd, &evaluated, sizeof(evaluated), MSG_NOSIGNAL), sizeof(evaluated));
    }
    auto child_status = 0;
    ASSERT_EQ(::waitpid(channels.child, &child_status, 0), channels.child);
    channels.child = -1;
    ASSERT_TRUE(WIFEXITED(child_status));
    ASSERT_EQ(WEXITSTATUS(child_status), 0);
    arena.destroy(true, true);
  }
  ASSERT_EQ(cudaFree(observed), cudaSuccess);
}
