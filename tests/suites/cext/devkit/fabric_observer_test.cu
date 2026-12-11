#include <gtest/gtest.h>

#include <xpool/devkit/timeline/fabricevent.hpp>

TEST(FabricObserverTest, RepeatsActualInvocationFactsWithoutLocalTraceIdentity) {
  const auto current = xpool::devkit::timeline::FabricAtnCurrent{
      .submission = {.key = {.instance_index = 0, .invocation_sequence = 7},
                     .layer_ordinal = 2,
                     .payload_rows = 8,
                     .dp_row_layout = xpool::ffn::DpRowLayout::UniformByRank,
                     .output_requirement = xpool::ffn::OutputRequirement::PerRankComplete,
                     .dp_rank_payload_rows = 8,
                     .forward_mode = xpool::ffn::ForwardMode::Decode}};
  auto event = xpool::devkit::timeline::Event{};
  const auto source = xpool::devkit::timeline::BatchSource{.producer = 2, .clock_domain_id = 3};
  ASSERT_TRUE(xpool::devkit::timeline::make_fabric_atn_event(
      current, source, 1, 0, xpool::hooks::FabricAtnAgentProtocolEvent::Kind::SubmissionPublished, 0, event));
  event.event_sequence = 1;
  EXPECT_NO_THROW(event.validate(2, 3));
  EXPECT_EQ(event.invocation_sequence, 7);
  EXPECT_EQ(event.raw_time_ns, 0);
  EXPECT_EQ(event.reserved_zero, 0);
  EXPECT_EQ(event.presence & (1U << 8), 0);
}

TEST(FabricObserverTest, AssociationUsesEndpointOperationAndActualSubmission) {
  using namespace xpool::devkit::timeline;
  using xpool::transport::OperationFact;
  using xpool::transport::OperationStatus;
  const auto submission =
      xpool::fabric::Submission{.key = {.instance_index = 2, .invocation_sequence = 7},
                                .layer_ordinal = 1,
                                .payload_rows = 8,
                                .dp_row_layout = xpool::ffn::DpRowLayout::UniformByRank,
                                .output_requirement = xpool::ffn::OutputRequirement::PerRankComplete,
                                .dp_rank_payload_rows = 8,
                                .forward_mode = xpool::ffn::ForwardMode::Decode};
  const auto source = BatchSource{.producer = 3, .clock_domain_id = 4};
  const auto operation = OperationFact{.sequence = 11,
                                       .status = OperationStatus::Available,
                                       .endpoint_owner = source.producer,
                                       .endpoint_sequence = 5,
                                       .generation = 1};

  auto event = Event{};
  ASSERT_TRUE(make_transport_fabric_association(submission, operation, source, 1, 4, 2, 12, event));
  event.event_sequence = 1;
  EXPECT_NO_THROW(event.validate(source.producer, source.clock_domain_id));
  EXPECT_EQ(event.kind, static_cast<std::uint32_t>(EventKind::TransportFabricAssociated));
  EXPECT_EQ(event.endpoint_sequence, operation.endpoint_sequence);
  EXPECT_EQ(event.operation_sequence, operation.sequence);
  EXPECT_EQ(event.invocation_sequence, submission.key.invocation_sequence);
  EXPECT_EQ(event.instance_rank, 4);
  EXPECT_EQ(event.pe, 2);

  EXPECT_FALSE(make_transport_fabric_association(submission, operation, source, 2, 4, 2, 12, event));
  EXPECT_EQ(event.operation_sequence, 0);
  EXPECT_FALSE(make_transport_fabric_association(submission, {}, source, 1, 4, 2, 12, event));
  EXPECT_FALSE(make_transport_fabric_association({}, operation, source, 1, 4, 2, 12, event));
}
