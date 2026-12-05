#include <cstddef>
#include <cstdint>

#include <cuda/std/span>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <xpool/devkit/timeline/association.hpp>
#include <xpool/devkit/timeline/collection.cuh>
#include <xpool/macros.hpp>

namespace {

using xpool::devkit::timeline::AssociationRecordingFacts;
using xpool::devkit::timeline::BufferView;
using xpool::devkit::timeline::commit_device;
using xpool::devkit::timeline::CommitStatus;
using xpool::devkit::timeline::DeviceEventSource;
using xpool::devkit::timeline::DeviceSourceState;
using xpool::devkit::timeline::Event;
using xpool::devkit::timeline::make_association_event;
using xpool::devkit::timeline::ReleaseStatus;
using xpool::devkit::timeline::ReserveResult;
using xpool::devkit::timeline::ReserveStatus;
using xpool::devkit::timeline::SlotControl;
using xpool::devkit::timeline::SlotPoolState;
using xpool::devkit::timeline::SourceCounts;
using xpool::devkit::timeline::try_reserve_device;
using Context = xpool::hooks::FabricAtnAgentAssociationEvent::Context;

// This target exercises Device assembly and the real bounded Source directly.
// Entry and recording facts are supplied by the fixture.
struct Arena {
  Event events[1]{};
  SlotControl slots[1]{};
  SlotPoolState pool{};
  DeviceSourceState source{};
};

struct Observation {
  bool assembled = false;
  bool next_assembled = false;
  Event candidate{.graph_owner = 99, .graph_execution = 22, .data4 = 5};
  ReserveResult reservations[3]{};
  CommitStatus commits[3]{CommitStatus::StaleToken, CommitStatus::StaleToken, CommitStatus::StaleToken};
  bool acquired[2]{};
  Event records[2]{};
  ReleaseStatus releases[2]{ReleaseStatus::NotAcquired, ReleaseStatus::NotAcquired};
  SourceCounts counts{};
};

Context entry() {
  return {.operation = {.sequence = 41,
                        .status = xpool::transport::OperationStatus::Available,
                        .endpoint_owner = 7,
                        .endpoint_sequence = 2,
                        .generation = 6},
          .submission = {.key = {.instance_index = 2, .invocation_sequence = 9},
                         .layer_ordinal = 4,
                         .payload_rows = 8,
                         .dp_row_layout = xpool::ffn::DpRowLayout::PackedByRank,
                         .output_requirement = xpool::ffn::OutputRequirement::PerRankComplete,
                         .dp_rank_payload_rows = 0,
                         .forward_mode = xpool::ffn::ForwardMode::Idle},
          .instance_rank = 3,
          .pe = 1};
}

AssociationRecordingFacts recording() {
  return {.source = {.producer = 7, .clock_domain_id = 3}, .generation = 6, .raw_time_ns = 0};
}

XPOOL_DEVICE_FN BufferView descriptor(Arena *arena) {
  return {.source = {.producer = 7, .clock_domain_id = 3},
          .events = arena->events,
          .slots = arena->slots,
          .pool_state = &arena->pool,
          .source_state = &arena->source,
          .capacity = 1};
}

XPOOL_DEVICE_FN DeviceEventSource source(Arena *arena) {
  const auto buffer = descriptor(arena);
  return {buffer.source, cuda::std::span{buffer.events, buffer.capacity},
          cuda::std::span{buffer.slots, buffer.capacity}, *buffer.pool_state, *buffer.source_state};
}

XPOOL_DEVICE_FN void attempt(Arena *arena, Observation *out, std::size_t index, const Event &event) {
  const auto buffer = descriptor(arena);
  const auto reserved = try_reserve_device(buffer);
  out->reservations[index] = reserved;
  if (reserved.status == ReserveStatus::Reserved) {
    out->commits[index] = commit_device(buffer, reserved.token, event);
  }
}

XPOOL_DEVICE_FN void consume(Arena *arena, Observation *out, std::size_t index) {
  const auto current = source(arena);
  const auto read = current.try_acquire();
  out->acquired[index] = read.acquired;
  if (read.acquired) {
    out->records[index] = *read.event;
    out->releases[index] = current.release(read.token);
  }
}

XPOOL_KERNEL_FN void copied_entry(Arena *arena, Observation *out, Context context, AssociationRecordingFacts facts) {
  const auto copied = context;
  context.operation.sequence = 42;
  context.submission.key.invocation_sequence = 10;
  context.submission.layer_ordinal = 5;
  out->assembled = make_association_event(copied, facts, out->candidate);
  if (out->assembled) {
    attempt(arena, out, 0, out->candidate);
    consume(arena, out, 0);
  }
  out->counts = source(arena).quiescent_counts();
}

// An independently supplied valid 200 fixture, not a Protocol adapter. It
// repeats the same Invocation facts and carries no Operation fields.
XPOOL_DEVICE_FN Event prepared(const AssociationRecordingFacts &facts) {
  return {.raw_time_ns = facts.raw_time_ns,
          .clock_domain_id = facts.source.clock_domain_id,
          .kind = 200,
          .presence = 0x20e21,
          .generation = facts.generation,
          .instance_index = 2,
          .invocation_sequence = 9,
          .layer_ordinal = 4,
          .payload_rows = 8,
          .dp_rank_payload_rows = 0,
          .forward_mode = 4,
          .output_requirement = 1,
          .dp_row_layout = 2,
          .role = 2,
          .pe = 1};
}

XPOOL_KERNEL_FN void independent_loss(Arena *arena, Observation *out, Context context, AssociationRecordingFacts facts,
                                      bool association_first) {
  out->assembled = make_association_event(context, facts, out->candidate);
  if (!out->assembled) {
    return;
  }
  const auto ordinary = prepared(facts);
  if (association_first) {
    attempt(arena, out, 0, out->candidate);
    attempt(arena, out, 1, ordinary);
    consume(arena, out, 0);
    // The owner supplies the next operation's facts even though the preceding
    // Prepared event was lost.
    context.operation.sequence = 42;
    context.submission.key.invocation_sequence = 10;
    auto next = Event{};
    out->next_assembled = make_association_event(context, facts, next);
    if (out->next_assembled) {
      attempt(arena, out, 2, next);
    }
    consume(arena, out, 1);
  } else {
    auto preceding = ordinary;
    preceding.invocation_sequence = 8;
    attempt(arena, out, 0, preceding);
    attempt(arena, out, 1, out->candidate);
    consume(arena, out, 0);
    // Capacity becomes available between the two attempts. The ordinary event
    // still uses its own current facts after the association attempt was Full.
    attempt(arena, out, 2, ordinary);
    consume(arena, out, 1);
  }
  out->counts = source(arena).quiescent_counts();
}

class TimelineAssociationDeviceTest : public ::testing::Test {
protected:
  Arena *arena = nullptr;
  Observation *out = nullptr;
  cudaStream_t stream = nullptr;
  Observation observed{};

  void SetUp() override {
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&arena, sizeof(Arena)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&out, sizeof(Observation)), cudaSuccess);
    ASSERT_NO_FATAL_FAILURE(reset());
  }

  void TearDown() override {
    if (stream != nullptr) {
      const auto completed = cudaStreamSynchronize(stream);
      EXPECT_EQ(completed, cudaSuccess);
      if (completed != cudaSuccess) {
        return;
      }
    }
    if (arena != nullptr) {
      EXPECT_EQ(cudaFree(arena), cudaSuccess);
    }
    if (out != nullptr) {
      EXPECT_EQ(cudaFree(out), cudaSuccess);
    }
    if (stream != nullptr) {
      EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
    }
  }

  void reset() {
    const auto initial = Arena{};
    observed = Observation{};
    ASSERT_EQ(cudaMemcpy(arena, &initial, sizeof(initial), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(out, &observed, sizeof(observed), cudaMemcpyHostToDevice), cudaSuccess);
  }

  void pull() {
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&observed, out, sizeof(observed), cudaMemcpyDeviceToHost), cudaSuccess);
  }

  void check_loss_counts() {
    ASSERT_TRUE(observed.assembled);
    ASSERT_TRUE(observed.acquired[0]);
    ASSERT_TRUE(observed.acquired[1]);
    EXPECT_EQ(observed.reservations[0].status, ReserveStatus::Reserved);
    EXPECT_EQ(observed.reservations[1].status, ReserveStatus::Full);
    EXPECT_EQ(observed.reservations[1].token.event_sequence, 0U);
    EXPECT_EQ(observed.reservations[2].status, ReserveStatus::Reserved);
    EXPECT_EQ(observed.commits[0], CommitStatus::Committed);
    EXPECT_EQ(observed.commits[2], CommitStatus::Committed);
    EXPECT_EQ(observed.releases[0], ReleaseStatus::Released);
    EXPECT_EQ(observed.releases[1], ReleaseStatus::Released);
    EXPECT_EQ(observed.records[0].event_sequence, 1U);
    EXPECT_EQ(observed.records[1].event_sequence, 3U);
    EXPECT_EQ(observed.candidate.event_sequence, 0U);
    EXPECT_EQ(observed.counts.attempted, 3U);
    EXPECT_EQ(observed.counts.committed, 2U);
    EXPECT_EQ(observed.counts.dropped_full, 1U);
    EXPECT_EQ(observed.counts.abandoned, 0U);
    EXPECT_EQ(observed.counts.stale_token, 0U);
    EXPECT_EQ(observed.counts.duplicate_commit, 0U);
    EXPECT_EQ(observed.counts.pending, 0U);
    EXPECT_TRUE(observed.counts.exact_totals);
    EXPECT_NO_THROW(observed.records[0].validate(7, 3));
    EXPECT_NO_THROW(observed.records[1].validate(7, 3));
  }
};

} // namespace

TEST_F(TimelineAssociationDeviceTest, CopiedFactsReachSourceWithZeroContributionAndTimestamp) {
  copied_entry<<<1, 1, 0, stream>>>(arena, out, entry(), recording());
  ASSERT_NO_FATAL_FAILURE(pull());
  ASSERT_TRUE(observed.assembled);
  ASSERT_TRUE(observed.acquired[0]);
  EXPECT_EQ(observed.commits[0], CommitStatus::Committed);
  EXPECT_EQ(observed.releases[0], ReleaseStatus::Released);
  const auto expected = Event{.event_sequence = 1,
                              .clock_domain_id = 3,
                              .kind = 450,
                              .presence = 0x30e27,
                              .generation = 6,
                              .endpoint_owner = 7,
                              .endpoint_sequence = 2,
                              .operation_sequence = 41,
                              .instance_index = 2,
                              .invocation_sequence = 9,
                              .layer_ordinal = 4,
                              .payload_rows = 8,
                              .forward_mode = 4,
                              .output_requirement = 1,
                              .dp_row_layout = 2,
                              .role = 2,
                              .instance_rank = 3,
                              .pe = 1};
  EXPECT_EQ(observed.records[0], expected);
  EXPECT_EQ(observed.candidate.event_sequence, 0U);
  EXPECT_NO_THROW(observed.records[0].validate(7, 3));
  EXPECT_EQ(observed.counts.attempted, 1U);
  EXPECT_EQ(observed.counts.committed, 1U);
  EXPECT_EQ(observed.counts.pending, 0U);
}

TEST_F(TimelineAssociationDeviceTest, InvalidFactsPreserveOutputWithoutInventingEventAttempts) {
  for (auto scenario = 0; scenario < 7; ++scenario) {
    SCOPED_TRACE(scenario);
    ASSERT_NO_FATAL_FAILURE(reset());
    auto context = entry();
    auto facts = recording();
    switch (scenario) {
    case 0:
      context.operation.status = xpool::transport::OperationStatus::Unavailable;
      break;
    case 1:
      context.operation.status = xpool::transport::OperationStatus::Conflict;
      break;
    case 2:
      context.operation.status = xpool::transport::OperationStatus::IdentityExhausted;
      break;
    case 3:
      context.operation.endpoint_owner = 8;
      break;
    case 4:
      context.operation.generation = 7;
      break;
    case 5:
      facts.source.clock_domain_id = 0;
      break;
    case 6:
      context.submission.key.invocation_sequence = 0;
      break;
    }
    copied_entry<<<1, 1, 0, stream>>>(arena, out, context, facts);
    ASSERT_NO_FATAL_FAILURE(pull());
    EXPECT_FALSE(observed.assembled);
    EXPECT_FALSE(observed.acquired[0]);
    EXPECT_EQ(observed.candidate, Observation{}.candidate);
    EXPECT_EQ(observed.counts.attempted, 0U);
    EXPECT_EQ(observed.counts.committed, 0U);
    EXPECT_EQ(observed.counts.dropped_full, 0U);
    EXPECT_EQ(observed.counts.abandoned, 0U);
    EXPECT_EQ(observed.counts.pending, 0U);
  }
}

TEST_F(TimelineAssociationDeviceTest, LostPreparedKeepsAssociationAndNextOperationDistinct) {
  independent_loss<<<1, 1, 0, stream>>>(arena, out, entry(), recording(), true);
  ASSERT_NO_FATAL_FAILURE(pull());
  ASSERT_NO_FATAL_FAILURE(check_loss_counts());
  ASSERT_TRUE(observed.next_assembled);
  EXPECT_EQ(observed.records[0].kind, 450U);
  EXPECT_EQ(observed.records[0].operation_sequence, 41U);
  EXPECT_EQ(observed.records[0].invocation_sequence, 9U);
  EXPECT_EQ(observed.records[1].kind, 450U);
  EXPECT_EQ(observed.records[1].operation_sequence, 42U);
  EXPECT_EQ(observed.records[1].invocation_sequence, 10U);
}

TEST_F(TimelineAssociationDeviceTest, LostAssociationDoesNotSuppressIndependentPrepared) {
  independent_loss<<<1, 1, 0, stream>>>(arena, out, entry(), recording(), false);
  ASSERT_NO_FATAL_FAILURE(pull());
  ASSERT_NO_FATAL_FAILURE(check_loss_counts());
  EXPECT_EQ(observed.records[0].kind, 200U);
  EXPECT_EQ(observed.records[0].invocation_sequence, 8U);
  EXPECT_EQ(observed.records[1].kind, 200U);
  EXPECT_EQ(observed.records[1].invocation_sequence, 9U);
  EXPECT_EQ(observed.records[1].operation_sequence, 0U);
  EXPECT_EQ(observed.records[1].presence & ((1U << 1) | (1U << 2)), 0U);
}
