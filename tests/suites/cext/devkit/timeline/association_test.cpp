#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

#include <xpool/devkit/timeline/association.hpp>
#include <xpool/devkit/timeline/source.hpp>

namespace {

using xpool::devkit::timeline::AssociationRecordingFacts;
using xpool::devkit::timeline::CommitStatus;
using xpool::devkit::timeline::Event;
using xpool::devkit::timeline::HostEventSource;
using xpool::devkit::timeline::make_association_event;
using xpool::devkit::timeline::ReleaseStatus;
using xpool::devkit::timeline::ReserveStatus;
using xpool::devkit::timeline::SlotControl;
using xpool::devkit::timeline::SlotPoolState;
using xpool::devkit::timeline::SourceState;
using Context = xpool::hooks::FabricAtnAgentAssociationEvent::Context;
using xpool::transport::OperationStatus;

Context entry() {
  return {.operation = {.sequence = 1,
                        .status = OperationStatus::Available,
                        .endpoint_owner = 2,
                        .endpoint_sequence = 1,
                        .generation = 1},
          .submission = {.key = {.instance_index = 0, .invocation_sequence = 1},
                         .layer_ordinal = 0,
                         .payload_rows = 2,
                         .dp_row_layout = xpool::ffn::DpRowLayout::None,
                         .output_requirement = xpool::ffn::OutputRequirement::PerRankComplete,
                         .dp_rank_payload_rows = 2,
                         .forward_mode = xpool::ffn::ForwardMode::Decode},
          .instance_rank = 0,
          .pe = 0};
}

AssociationRecordingFacts recording() {
  return {.source = {.producer = 2, .clock_domain_id = 3}, .generation = 1, .raw_time_ns = 145};
}

void expect_rejected(const Context &context, const AssociationRecordingFacts &facts) {
  // Rejection must not leave a partial replacement that a caller can mistake
  // for its previous complete value.
  const auto previous = Event{.event_sequence = 123, .kind = 200, .data4 = 991};
  auto output = previous;
  EXPECT_FALSE(make_association_event(context, facts, output));
  EXPECT_EQ(output, previous);
}

} // namespace

TEST(TimelineAssociationTest, MatchesFixedC0PreparationRelation) {
  // normal_dense in tests/resources/observability/v7/causality.json.
  // The Source assigns sequence 5 when committing this entry.
  const auto expected = Event{
      .event_sequence = 5,
      .raw_time_ns = 145,
      .clock_domain_id = 3,
      .kind = 450,
      .presence = 0x30e27,
      .generation = 1,
      .endpoint_owner = 2,
      .endpoint_sequence = 1,
      .operation_sequence = 1,
      .instance_index = 0,
      .invocation_sequence = 1,
      .layer_ordinal = 0,
      .payload_rows = 2,
      .dp_rank_payload_rows = 2,
      .forward_mode = 2,
      .output_requirement = 1,
      .role = 2,
  };
  auto output = Event{
      .graph_owner = 99, .graph_execution = 7, .lease_sequence = 5, .reserved_zero = 12, .result_code = 3, .data4 = 8};
  ASSERT_TRUE(make_association_event(entry(), recording(), output));
  EXPECT_EQ(output.event_sequence, 0U);
  output.event_sequence = 5;
  EXPECT_EQ(output, expected);
  auto bytes = std::array<std::byte, Event::encoded_bytes>{};
  output.encode(bytes);
  for (std::size_t i = 136; i < 144; ++i)
    EXPECT_EQ(bytes[i], std::byte{0});
  EXPECT_NO_THROW(output.validate(2, 3));
}

TEST(TimelineAssociationTest, KeepsZeroContributionAndTimestampPresent) {
  auto context = entry();
  context.submission.dp_rank_payload_rows = 0;
  context.submission.forward_mode = xpool::ffn::ForwardMode::Idle;
  context.submission.dp_row_layout = xpool::ffn::DpRowLayout::PackedByRank;
  context.instance_rank = 3;
  context.pe = 1;
  auto facts = recording();
  facts.raw_time_ns = 0;
  auto output = Event{};
  ASSERT_TRUE(make_association_event(context, facts, output));
  EXPECT_EQ(output.dp_rank_payload_rows, 0U);
  EXPECT_NE(output.presence & (1U << 11), 0U);
  EXPECT_EQ(output.raw_time_ns, 0U);
  EXPECT_EQ(output.forward_mode, 4U);
  EXPECT_EQ(output.dp_row_layout, 2U);
  EXPECT_EQ(output.instance_rank, 3U);
  EXPECT_EQ(output.pe, 1);
  output.event_sequence = 1;
  EXPECT_NO_THROW(output.validate(2, 3));
}

TEST(TimelineAssociationTest, StoppedIdentityNeverBorrowsPositiveSequence) {
  for (auto status : {OperationStatus::Unavailable, OperationStatus::Conflict, OperationStatus::IdentityExhausted}) {
    auto context = entry();
    context.operation.status = status;
    expect_rejected(context, recording());
  }
}

TEST(TimelineAssociationTest, RequiresPositiveIdentityAndRecordingFacts) {
  for (auto member :
       {&xpool::transport::OperationFact::sequence, &xpool::transport::OperationFact::endpoint_owner,
        &xpool::transport::OperationFact::endpoint_sequence, &xpool::transport::OperationFact::generation}) {
    auto context = entry();
    context.operation.*member = 0;
    expect_rejected(context, recording());
  }
  auto facts = recording();
  facts.generation = 0;
  expect_rejected(entry(), facts);
  facts = recording();
  facts.source.producer = 0;
  expect_rejected(entry(), facts);
  facts = recording();
  facts.source.clock_domain_id = 0;
  expect_rejected(entry(), facts);
}

TEST(TimelineAssociationTest, RejectsForeignEndpointOrGeneration) {
  auto context = entry();
  context.operation.endpoint_owner = 7;
  expect_rejected(context, recording());
  context = entry();
  context.operation.generation = 2;
  expect_rejected(context, recording());
}

TEST(TimelineAssociationTest, RejectsInvalidSubmissionAndUnrepresentableSite) {
  using Mutation = void (*)(Context &);
  const auto mutations = std::array<Mutation, 7>{
      [](Context &context) { context.submission.key.invocation_sequence = 0; },
      [](Context &context) { context.submission.payload_rows = 0; },
      [](Context &context) { context.submission.dp_rank_payload_rows = 3; },
      [](Context &context) { context.submission.forward_mode = static_cast<xpool::ffn::ForwardMode>(3); },
      [](Context &context) { context.submission.output_requirement = static_cast<xpool::ffn::OutputRequirement>(0); },
      [](Context &context) { context.submission.dp_row_layout = static_cast<xpool::ffn::DpRowLayout>(3); },
      [](Context &context) { context.pe = -1; },
  };
  for (auto mutate : mutations) {
    auto context = entry();
    mutate(context);
    expect_rejected(context, recording());
  }
  if constexpr (sizeof(std::size_t) > sizeof(std::uint32_t)) {
    auto context = entry();
    context.instance_rank = static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) + 1;
    expect_rejected(context, recording());
  }
}

TEST(TimelineAssociationTest, PreservesFullWidthIdentitiesAndMaximumRank) {
  auto context = entry();
  context.operation.sequence = std::numeric_limits<std::uint64_t>::max();
  context.submission.key.invocation_sequence = std::numeric_limits<std::uint64_t>::max();
  context.instance_rank = std::numeric_limits<std::uint32_t>::max();
  auto output = Event{};
  ASSERT_TRUE(make_association_event(context, recording(), output));
  EXPECT_EQ(output.operation_sequence, std::numeric_limits<std::uint64_t>::max());
  EXPECT_EQ(output.invocation_sequence, std::numeric_limits<std::uint64_t>::max());
  EXPECT_EQ(output.instance_rank, std::numeric_limits<std::uint32_t>::max());
  output.event_sequence = 1;
  EXPECT_NO_THROW(output.validate(2, 3));
}

TEST(TimelineAssociationTest, CopiedEntrySurvivesMailboxAndSubmissionReuse) {
  auto word = xpool::transport::ObservationWord{41};
  auto state = xpool::transport::OperationState{};
  auto operation = state.observe(word);
  operation.endpoint_owner = 2;
  operation.endpoint_sequence = 1;
  operation.generation = 1;
  auto submission = entry().submission;
  submission.key.invocation_sequence = 9;
  const auto copied = Context{.operation = operation, .submission = submission};
  word.operation_sequence = 42;
  operation = state.observe(word);
  submission.key.invocation_sequence = 10;
  submission.layer_ordinal = 3;
  auto output = Event{};
  ASSERT_TRUE(make_association_event(copied, recording(), output));
  EXPECT_EQ(output.operation_sequence, 41U);
  EXPECT_EQ(output.invocation_sequence, 9U);
  EXPECT_EQ(output.layer_ordinal, 0U);
}

TEST(TimelineAssociationTest, DifferentEndpointContributionsKeepOneInvocation) {
  auto first = Event{};
  ASSERT_TRUE(make_association_event(entry(), recording(), first));
  auto context = entry();
  context.operation.endpoint_owner = 7;
  context.instance_rank = 1;
  context.pe = 1;
  auto facts = recording();
  facts.source.producer = 7;
  auto second = Event{};
  ASSERT_TRUE(make_association_event(context, facts, second));
  EXPECT_EQ(first.generation, second.generation);
  EXPECT_EQ(first.instance_index, second.instance_index);
  EXPECT_EQ(first.invocation_sequence, second.invocation_sequence);
  EXPECT_NE(first.endpoint_owner, second.endpoint_owner);
  EXPECT_NE(first.instance_rank, second.instance_rank);
}

TEST(TimelineAssociationTest, SourceFullPreservesOperationAndInvocation) {
  auto events = std::array<Event, 1>{};
  auto slots = std::array<SlotControl, 1>{};
  auto pool_state = SlotPoolState{};
  auto source_state = SourceState{};
  auto source = HostEventSource{recording().source, events, slots, pool_state, source_state};
  auto relation = Event{};
  ASSERT_TRUE(make_association_event(entry(), recording(), relation));
  const auto first = source.try_reserve();
  ASSERT_EQ(first.status, ReserveStatus::Reserved);
  ASSERT_EQ(source.commit(first.token, relation), CommitStatus::Committed);
  EXPECT_EQ(source.try_reserve().status, ReserveStatus::Full);
  const auto read = source.try_acquire();
  ASSERT_TRUE(read.acquired);
  EXPECT_EQ(read.event->event_sequence, first.token.event_sequence);
  EXPECT_EQ(read.event->operation_sequence, 1U);
  EXPECT_EQ(read.event->invocation_sequence, 1U);
  EXPECT_NO_THROW(read.event->validate(2, 3));
  ASSERT_EQ(source.release(read.token), ReleaseStatus::Released);
  const auto next = source.try_reserve();
  ASSERT_EQ(next.status, ReserveStatus::Reserved);
  EXPECT_GT(next.token.event_sequence, first.token.event_sequence + 1);
  EXPECT_EQ(source.commit(next.token, relation), CommitStatus::Committed);
  const auto second_read = source.try_acquire();
  ASSERT_TRUE(second_read.acquired);
  EXPECT_EQ(second_read.event->operation_sequence, 1U);
  EXPECT_EQ(second_read.event->invocation_sequence, 1U);
  EXPECT_EQ(source.release(second_read.token), ReleaseStatus::Released);
  EXPECT_EQ(relation.event_sequence, 0U);
}
