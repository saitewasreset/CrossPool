#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <xpool/arena.hpp>
#include <xpool/devkit/adapters.hpp>
#include <xpool/devkit/timeline/chunk.hpp>
#include <xpool/devkit/timeline/fabricrecording.cuh>
#include <xpool/devkit/timeline/fabricruntime.hpp>
#include <xpool/devkit/timeline/preparation.hpp>
#include <xpool/devkit/timeline/resource.hpp>
#include <xpool/hooks.cuh>
#include <xpool/transport/arena.cuh>
#include <xpool/transport/atnagent.hpp>
#include <xpool/transport/protocol.cuh>
#include <xpool/utils/wait.cuh>

namespace {
namespace timeline = xpool::devkit::timeline;
namespace observer = xpool::devkit::fabric_observer;
using Context = xpool::hooks::FabricAtnAgentAssociationEvent::Context;
using Protocol = xpool::hooks::FabricAtnAgentProtocolEvent;

constexpr auto slot_count = std::size_t{16};

struct Observation {
  timeline::SourceCounts counts{};
  timeline::FabricProgress progress{};
  bool installed = false;
  bool held_all_slots = false;
  bool abandoned_all = false;
};

timeline::IdentityUuid uuid(unsigned value) {
  auto result = timeline::IdentityUuid{};
  result.back() = static_cast<std::byte>(value);
  return result;
}

XPOOL_DEVICE_FN Context entry(std::uint64_t instance = 0) {
  return {.operation = {.sequence = 41 + instance,
                        .status = xpool::transport::OperationStatus::Available,
                        .endpoint_owner = 2,
                        .endpoint_sequence = 1 + instance,
                        .generation = 1},
          .submission = {.key = {instance, 9},
                         .payload_rows = 4,
                         .dp_row_layout = xpool::ffn::DpRowLayout::None,
                         .output_requirement = xpool::ffn::OutputRequirement::PerRankComplete,
                         .dp_rank_payload_rows = 4,
                         .forward_mode = xpool::ffn::ForwardMode::Decode},
          .instance_rank = 0,
          .pe = 0};
}

XPOOL_DEVICE_FN void prepare(Context &context) {
  // The actual recording owner consumes Submission, not Arena memory. These
  // tests exercise real Hook dispatch and collection, not NVSHMEM execution.
  const auto arena = xpool::fabric::ArenaView{};
  auto prepared = Protocol::Context{.arena = arena,
                                    .instance_index = context.submission.key.instance_index,
                                    .kind = Protocol::Kind::SubmissionPrepared,
                                    .submission = &context.submission};
  Protocol::prepare(prepared);
}

XPOOL_DEVICE_FN void ordinary(Context &context, Protocol::Kind kind = Protocol::Kind::SubmissionPrepared) {
  const auto arena = xpool::fabric::ArenaView{};
  Protocol::hooks({.arena = arena,
                   .instance_index = context.submission.key.instance_index,
                   .kind = kind,
                   .submission = &context.submission});
}

XPOOL_DEVICE_FN void sample(Observation *out, timeline::FabricRecordingView view) {
  out->installed = timeline::detail::valid(view.buffer);
  if (out->installed) {
    // The Collector may run concurrently. Sample atomic progress, not a
    // purported quiescent slot scan or Host dereference of mutable storage.
    out->counts = timeline::detail::source(view.buffer).progress().counts;
    out->progress = timeline::fabric_progress(view, false);
  }
}

XPOOL_KERNEL_FN void interleaved_entries(Observation *out) {
  const auto view = timeline::fabric_recording_view();
  auto first = entry(0);
  auto second = entry(1);
  prepare(first);
  prepare(second);
  xpool::hooks::FabricAtnAgentAssociationEvent::hooks(first);
  ordinary(first);
  xpool::hooks::FabricAtnAgentAssociationEvent::hooks(second);
  ordinary(second);
  ++first.submission.key.invocation_sequence;
  first.operation.sequence = 43;
  prepare(first);
  xpool::hooks::FabricAtnAgentAssociationEvent::hooks(first);
  ordinary(first);
  sample(out, view);
}

enum class Rejection {
  Unavailable,
  Conflict,
  Exhausted,
  ForeignProducer,
  ForeignGeneration,
  ForeignPe,
  ZeroIdentity,
  InvalidSubmission,
  InvalidRank,
  InvalidStatus,
  NegativePe,
  MissingPreparation,
  StaleKey,
  InvalidInstance,
  Finished,
};

XPOOL_KERNEL_FN void rejected_entry(Observation *out, Rejection rejection) {
  const auto view = timeline::fabric_recording_view();
  auto context = entry();
  if (rejection != Rejection::MissingPreparation)
    prepare(context);
  switch (rejection) {
  case Rejection::Unavailable:
    context.operation.status = xpool::transport::OperationStatus::Unavailable;
    break;
  case Rejection::Conflict:
    context.operation.status = xpool::transport::OperationStatus::Conflict;
    break;
  case Rejection::Exhausted:
    context.operation.status = xpool::transport::OperationStatus::IdentityExhausted;
    break;
  case Rejection::ForeignProducer:
    context.operation.endpoint_owner = 4;
    break;
  case Rejection::ForeignGeneration:
    context.operation.generation = 2;
    break;
  case Rejection::ForeignPe:
    context.pe = 1;
    break;
  case Rejection::ZeroIdentity:
    context.operation.sequence = 0;
    break;
  case Rejection::InvalidSubmission:
    context.submission.dp_rank_payload_rows = 5;
    break;
  case Rejection::InvalidRank:
    context.instance_rank = std::size_t{std::numeric_limits<std::uint32_t>::max()} + 1;
    break;
  case Rejection::InvalidStatus:
    context.operation.status = static_cast<xpool::transport::OperationStatus>(99);
    break;
  case Rejection::NegativePe:
    context.pe = -1;
    break;
  case Rejection::MissingPreparation:
    break;
  case Rejection::StaleKey:
    ++context.submission.key.invocation_sequence;
    break;
  case Rejection::InvalidInstance:
    context.submission.key.instance_index = 2;
    break;
  case Rejection::Finished:
    timeline::finish_fabric_atnagent(view, context.submission.key);
    break;
  }
  xpool::hooks::FabricAtnAgentAssociationEvent::hooks(context);
  sample(out, view);
}

XPOOL_KERNEL_FN void unavailable_association(Observation *out, bool stopped) {
  const auto view = timeline::fabric_recording_view();
  auto context = entry();
  prepare(context);
  if (stopped)
    timeline::detail::source(view.buffer).stop();
  xpool::hooks::FabricAtnAgentAssociationEvent::hooks(context);
  sample(out, view);
}

XPOOL_KERNEL_FN void independent_attempts(Observation *out, bool association_full) {
  const auto view = timeline::fabric_recording_view();
  timeline::WriteToken held[slot_count]{};
  out->held_all_slots = view.buffer.capacity == slot_count;
  out->abandoned_all = true;
  // Pending writes cannot be reclaimed by the concurrent Collector. Filling
  // the initially empty Source this way makes Full independent of scheduling.
  for (auto index = std::size_t{0}; index < slot_count; ++index) {
    const auto result = timeline::try_reserve_device(view.buffer);
    held[index] = result.token;
    out->held_all_slots = out->held_all_slots && result.status == timeline::ReserveStatus::Reserved;
  }
  auto context = entry();
  prepare(context);
  if (association_full)
    xpool::hooks::FabricAtnAgentAssociationEvent::hooks(context);
  else
    ordinary(context);
  for (const auto token : held)
    out->abandoned_all =
        (timeline::abandon_device(view.buffer, token) == timeline::AbandonStatus::Abandoned) && out->abandoned_all;
  if (association_full)
    ordinary(context);
  else
    xpool::hooks::FabricAtnAgentAssociationEvent::hooks(context);
  // The ordinary-first variant deliberately probes listener independence;
  // production always dispatches association first after Submission preparation.
  sample(out, view);
}

XPOOL_KERNEL_FN void ordinary_without_association(Observation *out, bool missing_operation) {
  const auto view = timeline::fabric_recording_view();
  auto context = entry();
  prepare(context);
  if (missing_operation) {
    context.operation.status = xpool::transport::OperationStatus::Unavailable;
    xpool::hooks::FabricAtnAgentAssociationEvent::hooks(context);
  }
  ordinary(context, missing_operation ? Protocol::Kind::SubmissionPrepared : Protocol::Kind::SubmissionPublished);
  sample(out, view);
}

class TimelineAssociationHookTest : public testing::Test {
protected:
  std::filesystem::path directory;
  cudaStream_t stream = nullptr;
  Observation *device_output = nullptr;
  Observation observed{};
  bool activated = false;
  bool device_retired = false;
  bool retired = false;

  void SetUp() override {
    ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
    auto pattern = (std::filesystem::temp_directory_path() / "xpool-b2-association-XXXXXX").string();
    const auto created = ::mkdtemp(pattern.data());
    ASSERT_NE(created, nullptr);
    directory = created;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&device_output, sizeof(Observation)), cudaSuccess);
    ASSERT_EQ(cudaMemset(device_output, 0, sizeof(Observation)), cudaSuccess);
  }

  void start(bool prime_collection = false) {
    // CTest runs each case in a fresh process, matching preparation's single
    // lifetime. Reuse B1's real owner/metadata/JoinPost path; install no test API.
    auto observers = xpool::debug::Options{};
    observers.transport_observer.enable = true;
    observers.fabric_observer.enable = true;
    auto options = timeline::Options{};
    options.device_event_slot_capacity = slot_count;
    options.collection_interval_ms = 1;
    const auto policy = timeline::make_collection_policy(options, observers);
    auto &preparation = timeline::ProcessPreparation::singleton();
    preparation.configure(policy);
    const auto budgets = preparation.budgets();
    ASSERT_TRUE(budgets);
    const auto source = timeline::BatchSource{uuid(99), 2, 2};
    const auto metadata = timeline::MetadataRegistry::create(
        budgets->host, source, policy,
        {.transport = timeline::MetadataCapability::Enabled, .fabric = timeline::MetadataCapability::Enabled});
    metadata->add_device({{uuid(1), uuid(200), 101, xpool::RuntimeRole::AtnAgent}, {uuid(99), 1, 1}}, source, 0,
                         "GPU-test-atn", 1);
    metadata->add_device({{uuid(2), uuid(200), 102, xpool::RuntimeRole::FfnAgent}, {uuid(99), 3, 1}}, {uuid(99), 4, 3},
                         0, "GPU-test-ffn", 1);
    metadata->add_device({{uuid(3), uuid(200), 103, xpool::RuntimeRole::Instance}, {uuid(99), 5, 1}}, {uuid(99), 6, 4},
                         0, "GPU-test-instance0", 1);
    metadata->add_device({{uuid(4), uuid(200), 104, xpool::RuntimeRole::Instance}, {uuid(99), 7, 1}}, {uuid(99), 8, 5},
                         0, "GPU-test-instance1", 1);
    metadata->add_generation(1, "00000000000000010000000000000002", 1, 1, true);
    metadata->add_pe_member(1, 0, 1, 2);
    metadata->add_pe_member(1, 1, 3, 4);
    metadata->add_model(1, 0, "test/model0", 1, 1, 1);
    metadata->add_model(1, 1, "test/model1", 1, 1, 1);
    metadata->add_endpoint(2, 1, 1, 0, 0, "test/model0", "0000000000000001", 6);
    metadata->add_endpoint(2, 2, 1, 1, 0, "test/model1", "0000000000000002", 8);
    auto projection = xpool::fabric::ArenaProjection{.generation_high = 1,
                                                     .generation_low = 2,
                                                     .uid = {},
                                                     .atnagent_count = 1,
                                                     .ffnagent_count = 1,
                                                     .executor_lane_count = 1,
                                                     .scheduler = xpool::fabric::SchedulerPolicy::fifo(),
                                                     .instances = {{.decode_payload_row_capacity = 8,
                                                                    .prefill_payload_row_capacity = 8,
                                                                    .payload_dtype = c10::ScalarType::BFloat16,
                                                                    .hidden_size = 4,
                                                                    .group_sum_complete_admitted = false,
                                                                    .atn_tp_size = 1,
                                                                    .atn_dp_size = 1,
                                                                    .atnagent_indices = {0},
                                                                    .layers = {{.layer_id = 0,
                                                                                .kind = xpool::ffn::LayerKind::Dense,
                                                                                .effective_topk = 0,
                                                                                .ffnagent_indices = {0}}}}}};
    projection.instances.push_back(projection.instances.front());
    observer::prepare(metadata, 1, projection, 0, 0, directory.string());
    if (prime_collection) {
      // No workers or producers are running yet. Complete one empty transfer
      // on the registered channel before the persistent Resident is launched.
      const auto registered = preparation.collection_service()->device_source(source);
      ASSERT_TRUE(registered);
      auto &channel = *registered->channel;
      ASSERT_FALSE(channel.activation_attempted());
      channel.activate();
      ASSERT_TRUE(channel.tick(false));
      ASSERT_TRUE(channel.in_flight());
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
      while (channel.in_flight() && std::chrono::steady_clock::now() < deadline) {
        if (!channel.tick(false))
          std::this_thread::sleep_for(std::chrono::milliseconds{1});
      }
      ASSERT_FALSE(channel.in_flight()) << "empty collection did not complete reclamation";
    }
    const auto layout = xpool::fabric::ArenaLayout::create(1, 1, 2, 1, 2, 2, 2, 64, 0);
    auto joined =
        xpool::hooks::FabricJoinPostEvent::Context{.device = 0, .pe = 0, .layout = layout, .projection = projection};
    activated = true;
    observer::HostAdapter::observe(joined);
  }

  void pull() {
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&observed, device_output, sizeof(observed), cudaMemcpyDeviceToHost), cudaSuccess);
  }

  void retire() {
    if (retired)
      return;
    if (stream)
      ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    if (!activated) {
      ASSERT_TRUE(observer::cancel_preparation());
      retired = true;
      return;
    }
    if (!device_retired) {
      // The test owns every production user and captures no Graph references.
      auto finalizing = xpool::hooks::FabricFinalizePreEvent::Context{.device = 0};
      observer::HostAdapter::observe(finalizing);
      device_retired = true;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (!observer::finish_retirement() && std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    ASSERT_TRUE(observer::finish_retirement());
    retired = true;
    EXPECT_TRUE(observer::recording_progress().exact);
  }

  void TearDown() override {
    ASSERT_NO_FATAL_FAILURE(retire());
    // Failed completion/retirement returns above and retains storage. Do not
    // free a pointer or remove output while its actual owner may still use it.
    if (device_output)
      EXPECT_EQ(cudaFree(device_output), cudaSuccess);
    if (stream)
      EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    if (!directory.empty())
      std::filesystem::remove_all(directory);
  }

  static std::string read_file(const std::filesystem::path &path) {
    auto input = std::ifstream{path, std::ios::binary};
    return {std::istreambuf_iterator<char>{input}, std::istreambuf_iterator<char>{}};
  }

  std::vector<timeline::Event> records() const {
    const auto run = timeline::format_identity_uuid(uuid(99));
    const auto raw = directory / ("timeline." + std::string{run.data(), run.size()});
    const auto metadata = read_file(raw / "metadata.2.1.json");
    EXPECT_FALSE(metadata.empty()) << raw;
    const auto definitions = timeline::ChunkMetadata{.run_id = uuid(99),
                                                     .producer_id = 2,
                                                     .revision = 1,
                                                     .clock_domain_id = 2,
                                                     .bytes = std::as_bytes(std::span{metadata})};
    auto events = std::vector<timeline::Event>{};
    const auto chunks = raw / "chunks/2";
    if (std::filesystem::exists(chunks)) {
      for (const auto &item : std::filesystem::directory_iterator{chunks}) {
        if (item.path().extension() != ".xpool")
          continue;
        const auto bytes = read_file(item.path());
        auto decoded = std::array<timeline::Event, slot_count>{};
        const auto chunk = timeline::Chunk::decode(std::as_bytes(std::span{bytes}), definitions, decoded, item.path());
        events.insert(events.end(), chunk.events.begin(), chunk.events.end());
      }
    }
    std::ranges::sort(events, {}, &timeline::Event::event_sequence);
    return events;
  }
};

enum class TransportRejection { OversizedRows, UnexpectedDpLayout };

struct TransportProbe {
  xpool::transport::ArenaView arena;
  xpool::transport::ObservationView observation;
  xpool::transport::ResidentState resident{};
  xpool::transport::OperationState issuer{};
  xpool::transport::OperationFact issued{};
  xpool::ffn::ResultCode result = xpool::ffn::ResultCode::Ok;
  bool claimed = false;
};

XPOOL_KERNEL_FN void publish_rejected_transport(TransportProbe *probe, TransportRejection rejection) {
  if (!probe)
    return; // Cold launch completes lazy setup without publishing a request.
  auto &mailbox = probe->arena.mailbox();
  // Wait on the Device protocol: a synchronous Host status copy can prevent
  // this peer from being enqueued while the Resident is still waiting for it.
  const auto deadline = xpool::utils::wait::Deadline::after(xpool::utils::wait::kDefaultTimeoutNanoseconds);
  while (mailbox.observe() == xpool::transport::MailboxStatus::Dormant) {
    if (deadline.expired())
      return;
    xpool::utils::wait::relax();
  }
  probe->claimed = mailbox.try_begin_staging();
  if (!probe->claimed)
    return;
  auto issuer = probe->observation;
  // Like an imported endpoint, the peer owns a separate P01 counter. The
  // production Resident consumes the shared word through its own state.
  issuer.state = &probe->issuer;
  probe->issued = issuer.claim();
  mailbox.payload_rows = rejection == TransportRejection::OversizedRows ? 2 : 1;
  mailbox.request = {.layer_ordinal = 0,
                     .forward_mode = xpool::ffn::ForwardMode::Decode,
                     .output_requirement = xpool::ffn::OutputRequirement::PerRankComplete,
                     .dp_row_layout = rejection == TransportRejection::UnexpectedDpLayout
                                          ? xpool::ffn::DpRowLayout::UniformByRank
                                          : xpool::ffn::DpRowLayout::None};
  mailbox.publish_request();
}

XPOOL_KERNEL_FN void sample_transport_rejection(TransportProbe *probe, Observation *out) {
  const auto view = timeline::fabric_recording_view();
  probe->result = probe->arena.mailbox().result_code;
  sample(out, view);
}

// Test-owned launch storage, not a second production Resident or collector.
// A failed completion check leaves this owner and its quota retained.
struct TransportProbeOwner {
  std::shared_ptr<TransportProbeOwner> retained;
  xpool::transport::Arena arena;
  timeline::MemoryBudget::Reservation charge;
  TransportProbe initial{};
  TransportProbe *device = nullptr;
  cudaStream_t stream = nullptr;
};

class TimelineAssociationTransportTest : public TimelineAssociationHookTest,
                                         public testing::WithParamInterface<TransportRejection> {
protected:
  std::shared_ptr<TransportProbeOwner> probe;

  static testing::AssertionResult completed(cudaStream_t value, std::chrono::steady_clock::time_point deadline) {
    if (!value)
      return testing::AssertionSuccess();
    while (true) {
      const auto status = cudaStreamQuery(value);
      if (status == cudaSuccess)
        return testing::AssertionSuccess();
      if (status != cudaErrorNotReady)
        return testing::AssertionFailure() << cudaGetErrorString(status);
      static_cast<void>(cudaGetLastError());
      if (std::chrono::steady_clock::now() >= deadline)
        return testing::AssertionFailure() << "CUDA stream did not complete before the deadline";
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
  }

  void start_transport() {
    // Complete the peer's first launch before a persistent kernel can wait
    // for it. Querying attributes alone does not finish all lazy setup.
    auto attributes = cudaFuncAttributes{};
    ASSERT_EQ(cudaFuncGetAttributes(&attributes, publish_rejected_transport), cudaSuccess);
    ASSERT_EQ(cudaFuncGetAttributes(&attributes, sample_transport_rejection), cudaSuccess);
    publish_rejected_transport<<<1, 1, 0, stream>>>(nullptr, GetParam());
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_TRUE(completed(stream, std::chrono::steady_clock::now() + std::chrono::seconds{5}));
    ASSERT_NO_FATAL_FAILURE(start(true));
    const auto budgets = timeline::ProcessPreparation::singleton().budgets();
    probe = timeline::make_budgeted_shared<TransportProbeOwner>(budgets->host, timeline::MemoryKind::Control, 2);
    probe->retained = probe;
    constexpr auto alignment = xpool::arena::kAllocationAlignment;
    constexpr auto bytes = (sizeof(TransportProbe) + alignment - 1) / alignment * alignment;
    probe->charge = budgets->device->reserve(timeline::MemoryKind::Control, bytes, 2);
    const auto pool = xpool::transport::ObservationPool::create(budgets->host, budgets->device, {uuid(99), 2, 2}, 0, 1);
    const auto layout = xpool::transport::ArenaLayout::create(0, 0, 0, 1, 0, 1, 1, 4, c10::ScalarType::BFloat16);
    probe->arena.allocate(0, layout, pool, 1);
    probe->initial.arena = probe->arena.view();
    probe->initial.observation = probe->arena.observation_view();
    ASSERT_EQ(cudaMalloc(&probe->device, bytes), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(probe->device, &probe->initial, sizeof(TransportProbe), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaStreamCreateWithFlags(&probe->stream, cudaStreamNonBlocking), cudaSuccess);
    // Invalid Transport geometry must return before touching this empty Fabric
    // view. The actual Resident performs validation and result publication.
    xpool::transport::launch_resident_kernel({&probe->device->arena, 1}, {}, &probe->device->resident, probe->stream,
                                             {&probe->device->observation, 1});
  }

  void TearDown() override {
    if (probe) {
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
      ASSERT_TRUE(completed(stream, deadline));
      ASSERT_TRUE(completed(probe->stream, deadline));
      // No IPC peer or captured Graph references exist in this fixture. Both
      // real kernel users have retired before either owner releases storage.
      if (probe->device) {
        ASSERT_EQ(cudaFree(probe->device), cudaSuccess);
        probe->device = nullptr;
      }
      probe->charge.reset();
      if (probe->arena)
        ASSERT_NO_THROW(probe->arena.destroy(true, true));
      if (probe->stream) {
        ASSERT_EQ(cudaStreamDestroy(probe->stream), cudaSuccess);
        probe->stream = nullptr;
      }
      probe->retained.reset();
      probe.reset();
    }
    TimelineAssociationHookTest::TearDown();
  }
};

TEST_P(TimelineAssociationTransportTest, RejectionBeforeFabricLeavesFabricSourceEmpty) {
  ASSERT_NO_FATAL_FAILURE(start_transport());
  publish_rejected_transport<<<1, 1, 0, stream>>>(probe->device, GetParam());
  ASSERT_EQ(cudaGetLastError(), cudaSuccess);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
  ASSERT_TRUE(completed(stream, deadline));
  ASSERT_TRUE(completed(probe->stream, deadline));
  ASSERT_EQ(probe->arena.mailbox_status(), xpool::transport::MailboxStatus::Evaluated);
  EXPECT_EQ(probe->arena.state().shutdown, 1U);
  sample_transport_rejection<<<1, 1, 0, stream>>>(probe->device, device_output);
  ASSERT_NO_FATAL_FAILURE(pull());
  auto actual = TransportProbe{};
  ASSERT_EQ(cudaMemcpy(&actual, probe->device, sizeof(actual), cudaMemcpyDeviceToHost), cudaSuccess);
  ASSERT_TRUE(actual.claimed);
  EXPECT_EQ(actual.result, xpool::ffn::ResultCode::ProtocolMismatch);
  EXPECT_EQ(actual.issued.status, xpool::transport::OperationStatus::Available);
  EXPECT_EQ(actual.issued.sequence, 1U);
  EXPECT_EQ(actual.issued.endpoint_owner, 2U);
  EXPECT_EQ(actual.issued.endpoint_sequence, 1U);
  EXPECT_EQ(actual.issued.generation, 1U);
  auto received = xpool::transport::OperationState{};
  ASSERT_EQ(cudaMemcpy(&received, actual.observation.state, sizeof(received), cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(received.status(), xpool::transport::OperationStatus::Available);
  EXPECT_EQ(received.last_sequence(), actual.issued.sequence);
  ASSERT_TRUE(observed.installed);
  EXPECT_EQ(observed.progress.diagnostics, 0U);
  EXPECT_EQ(observed.counts.attempted, 0U);
  EXPECT_EQ(observed.counts.committed, 0U);
  ASSERT_NO_FATAL_FAILURE(retire());
  EXPECT_TRUE(records().empty());
}

INSTANTIATE_TEST_SUITE_P(ArenaGeometry, TimelineAssociationTransportTest,
                         testing::Values(TransportRejection::OversizedRows, TransportRejection::UnexpectedDpLayout));

TEST_F(TimelineAssociationHookTest, PreparedAndAssociationMatchCurrentInvocationAcrossInstances) {
  ASSERT_NO_FATAL_FAILURE(start());
  interleaved_entries<<<1, 1, 0, stream>>>(device_output);
  ASSERT_NO_FATAL_FAILURE(pull());
  ASSERT_TRUE(observed.installed);
  EXPECT_EQ(observed.counts.attempted, 6U);
  EXPECT_EQ(observed.counts.committed, 6U);
  EXPECT_EQ(observed.progress.diagnostics, 0U);
  ASSERT_NO_FATAL_FAILURE(retire());
  const auto events = records();
  ASSERT_EQ(events.size(), 6U);
  for (auto index = std::size_t{0}; index < 3; ++index) {
    const auto &association = events[index * 2];
    const auto &prepared = events[index * 2 + 1];
    EXPECT_EQ(association.kind, 450U);
    EXPECT_EQ(prepared.kind, 200U);
    EXPECT_EQ(association.presence, 0x30e27U);
    EXPECT_EQ(prepared.presence, 0x20e21U);
    EXPECT_EQ(prepared.generation, association.generation);
    EXPECT_EQ(prepared.pe, association.pe);
    EXPECT_EQ(association.reserved_zero, 0U);
    EXPECT_EQ(prepared.reserved_zero, 0U);
    EXPECT_EQ(prepared.instance_index, association.instance_index);
    EXPECT_EQ(prepared.invocation_sequence, association.invocation_sequence);
    EXPECT_EQ(association.instance_index, index == 1 ? 1U : 0U);
    EXPECT_EQ(association.invocation_sequence, index == 2 ? 10U : 9U);
    EXPECT_EQ(association.operation_sequence, 41 + index);
    EXPECT_EQ(association.endpoint_owner, 2U);
    EXPECT_EQ(association.endpoint_sequence, index == 1 ? 2U : 1U);
    EXPECT_EQ(prepared.operation_sequence, 0U);
    EXPECT_EQ(association.generation, 1U);
    EXPECT_EQ(association.clock_domain_id, 2U);
    EXPECT_EQ(association.pe, 0);
    EXPECT_EQ(association.event_sequence, index * 2 + 1);
    EXPECT_EQ(prepared.event_sequence, association.event_sequence + 1);
    EXPECT_LE(association.raw_time_ns, prepared.raw_time_ns);
  }
}

TEST_F(TimelineAssociationHookTest, DisabledBindingLeavesSourceUninstalled) {
  unavailable_association<<<1, 1, 0, stream>>>(device_output, false);
  ASSERT_NO_FATAL_FAILURE(pull());
  EXPECT_FALSE(observed.installed);
  EXPECT_EQ(observed.counts.attempted, 0U);
}

TEST_F(TimelineAssociationHookTest, StoppedSourceMakesNoAssociationAttempt) {
  ASSERT_NO_FATAL_FAILURE(start());
  unavailable_association<<<1, 1, 0, stream>>>(device_output, true);
  ASSERT_NO_FATAL_FAILURE(pull());
  EXPECT_TRUE(observed.counts.stopped);
  EXPECT_EQ(observed.counts.attempted, 0U);
  EXPECT_EQ(observed.progress.diagnostics, 0U);
  ASSERT_NO_FATAL_FAILURE(retire());
  EXPECT_TRUE(records().empty());
}

TEST_F(TimelineAssociationHookTest, MissingOperationDoesNotSuppressPrepared) {
  ASSERT_NO_FATAL_FAILURE(start());
  ordinary_without_association<<<1, 1, 0, stream>>>(device_output, true);
  ASSERT_NO_FATAL_FAILURE(pull());
  EXPECT_EQ(observed.counts.attempted, 1U);
  EXPECT_EQ(observed.progress.diagnostics, static_cast<std::uint64_t>(timeline::FabricDiagnostic::MissingOperation));
  ASSERT_NO_FATAL_FAILURE(retire());
  const auto events = records();
  ASSERT_EQ(events.size(), 1U);
  EXPECT_EQ(events.front().kind, 200U);
  EXPECT_EQ(events.front().invocation_sequence, 9U);
}

TEST_F(TimelineAssociationHookTest, OrdinaryPublicationDoesNotDispatchAssociation) {
  ASSERT_NO_FATAL_FAILURE(start());
  ordinary_without_association<<<1, 1, 0, stream>>>(device_output, false);
  ASSERT_NO_FATAL_FAILURE(pull());
  ASSERT_NO_FATAL_FAILURE(retire());
  const auto events = records();
  ASSERT_EQ(events.size(), 1U);
  EXPECT_EQ(events.front().kind, 201U);
}

class TimelineAssociationFullTest : public TimelineAssociationHookTest, public testing::WithParamInterface<bool> {};

TEST_P(TimelineAssociationFullTest, FullListenerDoesNotSuppressItsPeer) {
  ASSERT_NO_FATAL_FAILURE(start());
  independent_attempts<<<1, 1, 0, stream>>>(device_output, GetParam());
  ASSERT_NO_FATAL_FAILURE(pull());
  ASSERT_TRUE(observed.held_all_slots);
  ASSERT_TRUE(observed.abandoned_all);
  EXPECT_EQ(observed.counts.attempted, slot_count + 2);
  EXPECT_EQ(observed.counts.committed, 1U);
  EXPECT_EQ(observed.counts.dropped_full, 1U);
  EXPECT_EQ(observed.counts.abandoned, slot_count);
  EXPECT_EQ(observed.counts.duplicate_commit, 0U);
  EXPECT_EQ(observed.counts.stale_token, 0U);
  EXPECT_EQ(observed.progress.diagnostics, 0U);
  ASSERT_NO_FATAL_FAILURE(retire());
  const auto events = records();
  ASSERT_EQ(events.size(), 1U);
  EXPECT_EQ(events.front().kind, GetParam() ? 200U : 450U);
  EXPECT_EQ(events.front().invocation_sequence, 9U);
  EXPECT_EQ(events.front().event_sequence, slot_count + 2);
}

INSTANTIATE_TEST_SUITE_P(WhichListenerIsFull, TimelineAssociationFullTest, testing::Bool());

struct RejectionCase {
  Rejection input;
  timeline::FabricDiagnostic diagnostic;
};
class TimelineAssociationRejectionTest : public TimelineAssociationHookTest,
                                         public testing::WithParamInterface<RejectionCase> {};

TEST_P(TimelineAssociationRejectionTest, RejectedFactsUseDiagnosticsWithoutSourceAttempts) {
  ASSERT_NO_FATAL_FAILURE(start());
  const auto test = GetParam();
  rejected_entry<<<1, 1, 0, stream>>>(device_output, test.input);
  ASSERT_NO_FATAL_FAILURE(pull());
  EXPECT_EQ(observed.counts.attempted, 0U);
  EXPECT_EQ(observed.counts.committed, 0U);
  EXPECT_EQ(observed.counts.abandoned, 0U);
  EXPECT_EQ(observed.counts.dropped_full, 0U);
  EXPECT_EQ(observed.progress.diagnostics, static_cast<std::uint64_t>(test.diagnostic));
  ASSERT_NO_FATAL_FAILURE(retire());
  EXPECT_TRUE(records().empty());
}

INSTANTIATE_TEST_SUITE_P(
    IdentityAndPreparation, TimelineAssociationRejectionTest,
    testing::Values(RejectionCase{Rejection::Unavailable, timeline::FabricDiagnostic::MissingOperation},
                    RejectionCase{Rejection::Conflict, timeline::FabricDiagnostic::ConflictingOperation},
                    RejectionCase{Rejection::Exhausted, timeline::FabricDiagnostic::MissingOperation},
                    RejectionCase{Rejection::ForeignProducer, timeline::FabricDiagnostic::SourceMismatch},
                    RejectionCase{Rejection::ForeignGeneration, timeline::FabricDiagnostic::SourceMismatch},
                    RejectionCase{Rejection::ForeignPe, timeline::FabricDiagnostic::SourceMismatch},
                    RejectionCase{Rejection::ZeroIdentity, timeline::FabricDiagnostic::InvalidFacts},
                    RejectionCase{Rejection::InvalidSubmission, timeline::FabricDiagnostic::InvalidFacts},
                    RejectionCase{Rejection::InvalidRank, timeline::FabricDiagnostic::InvalidFacts},
                    RejectionCase{Rejection::InvalidStatus, timeline::FabricDiagnostic::InvalidFacts},
                    RejectionCase{Rejection::NegativePe, timeline::FabricDiagnostic::InvalidFacts},
                    RejectionCase{Rejection::MissingPreparation, timeline::FabricDiagnostic::MissingTrace},
                    RejectionCase{Rejection::StaleKey, timeline::FabricDiagnostic::MissingTrace},
                    RejectionCase{Rejection::InvalidInstance, timeline::FabricDiagnostic::InvalidFacts},
                    RejectionCase{Rejection::Finished, timeline::FabricDiagnostic::MissingTrace}));

} // namespace
