#include <array>

#include <gtest/gtest.h>

#include <xpool/devkit/timeline/transportevent.hpp>

namespace timeline = xpool::devkit::timeline;

namespace {
timeline::TransportRecordingEndpoint endpoint() {
  auto value =
      timeline::TransportRecordingEndpoint{.endpoint_owner = 2, .endpoint_sequence = 1, .generation = 1, .role = 1};
  value.current.operation = {.sequence = 1,
                             .status = xpool::transport::OperationStatus::Available,
                             .endpoint_owner = 2,
                             .endpoint_sequence = 1,
                             .generation = 1};
  value.current.request = {.layer_ordinal = 0,
                           .forward_mode = xpool::ffn::ForwardMode::Decode,
                           .output_requirement = xpool::ffn::OutputRequirement::PerRankComplete,
                           .dp_row_layout = xpool::ffn::DpRowLayout::None};
  value.current.payload_rows = 2;
  return value;
}
} // namespace

TEST(TransportRecordingTest, PreservesSuccessThenActualShutdownAtClose) {
  auto current = endpoint();
  const auto source = timeline::BatchSource{.producer = 3, .clock_domain_id = 2};
  using Kind = xpool::hooks::TransportProtocolEventKind;
  const auto boundaries = std::array{Kind::ResultObserved, Kind::OutputCopied, Kind::Closed};
  auto sequence = std::uint64_t{0};
  for (const auto kind : boundaries) {
    current.current.observe_result(kind, kind == Kind::Closed ? xpool::ffn::ResultCode::Shutdown
                                                              : xpool::ffn::ResultCode::Ok);
    auto event = timeline::Event{};
    ASSERT_TRUE(timeline::make_transport_event(current, source, kind, 0, event));
    event.event_sequence = ++sequence;
    EXPECT_NO_THROW(event.validate(source.producer, source.clock_domain_id));
    EXPECT_EQ(event.result_code, kind == Kind::Closed ? 1U : 0U);
    EXPECT_EQ(event.raw_time_ns, 0);
    EXPECT_NE(event.presence & static_cast<std::uint32_t>(timeline::Presence::Result), 0U);
  }
}

TEST(TransportRecordingTest, ClosedWithoutPriorResultAndAnomalousRequestRetainActualResult) {
  for (const auto anomalous : {false, true}) {
    for (const auto result : {xpool::ffn::ResultCode::Shutdown, xpool::ffn::ResultCode::ProtocolMismatch}) {
      auto current = endpoint();
      if (anomalous)
        current.current.request.forward_mode = static_cast<xpool::ffn::ForwardMode>(99);
      current.current.observe_result(xpool::hooks::TransportProtocolEventKind::Closed, result);
      auto event = timeline::Event{};
      ASSERT_TRUE(timeline::make_transport_event(current, {.producer = 3, .clock_domain_id = 2},
                                                 xpool::hooks::TransportProtocolEventKind::Closed, 7, event));
      event.event_sequence = 1;
      EXPECT_NO_THROW(event.validate(3, 2));
      EXPECT_EQ(event.kind, anomalous ? 150U : 110U);
      EXPECT_EQ(event.result_code, static_cast<std::uint32_t>(result));
      if (anomalous) {
        EXPECT_EQ(event.data0, 110U);
      }
    }
  }
}

TEST(TransportRecordingTest, OpeningDoesNotInventAResultAndNonResultBoundariesDoNotReplaceIt) {
  auto current = endpoint();
  using Kind = xpool::hooks::TransportProtocolEventKind;
  current.current.observe_result(Kind::RequestStagingStarted, xpool::ffn::ResultCode::Ok);
  EXPECT_FALSE(current.current.result_known);
  auto event = timeline::Event{};
  ASSERT_TRUE(timeline::make_transport_event(current, {.producer = 3, .clock_domain_id = 2},
                                             Kind::RequestStagingStarted, 0, event));
  EXPECT_EQ(event.presence & static_cast<std::uint32_t>(timeline::Presence::Result), 0U);
  current.current.observe_result(Kind::ResultObserved, xpool::ffn::ResultCode::ProtocolMismatch);
  current.current.observe_result(Kind::OutputCopied, xpool::ffn::ResultCode::Ok);
  EXPECT_EQ(current.current.result, xpool::ffn::ResultCode::ProtocolMismatch);
}

TEST(TransportRecordingTest, AcknowledgementUsesOldKernelFactsAfterNextClaim) {
  auto recording = endpoint();
  const auto retiring = recording.current;

  recording.current.operation.sequence = retiring.operation.sequence + 1;
  recording.current.request.layer_ordinal = retiring.request.layer_ordinal + 1;
  recording.current.payload_rows = retiring.payload_rows + 1;

  const auto source = timeline::BatchSource{.producer = 3, .clock_domain_id = 2};
  auto event = timeline::Event{};
  ASSERT_TRUE(timeline::make_transport_acknowledgement(recording, source, retiring.operation, retiring.request,
                                                       retiring.payload_rows, xpool::ffn::ResultCode::Ok, 7, event));
  event.event_sequence = 1;
  EXPECT_NO_THROW(event.validate(source.producer, source.clock_domain_id));
  EXPECT_EQ(event.kind, static_cast<std::uint32_t>(timeline::EventKind::ResultAcknowledged));
  EXPECT_EQ(event.operation_sequence, retiring.operation.sequence);
  EXPECT_EQ(event.layer_ordinal, retiring.request.layer_ordinal);
  EXPECT_EQ(event.payload_rows, retiring.payload_rows);
  EXPECT_EQ(recording.current.operation.sequence, retiring.operation.sequence + 1);
}

TEST(TransportRecordingTest, AddsOnlyTheClaimedGraphExecution) {
  auto recording = endpoint();
  const auto source = timeline::BatchSource{.producer = 3, .clock_domain_id = 2};
  const auto slot = timeline::GraphContextSlot{.graph = {.owner = 4, .execution = 5}, .generation = 5};
  const auto prior = timeline::GraphContextRef{&slot, 3};
  const auto matching = timeline::GraphContextRef{&slot, 5};
  EXPECT_EQ(prior.resolve().execution, 0);

  recording.current.graph = matching.resolve();
  auto event = timeline::Event{};
  ASSERT_TRUE(timeline::make_transport_event(
      recording, source, xpool::hooks::TransportProtocolEventKind::RequestStagingStarted, 0, event));
  event.event_sequence = 1;
  EXPECT_NO_THROW(event.validate(source.producer, source.clock_domain_id));
  EXPECT_EQ(event.graph_owner, 4);
  EXPECT_EQ(event.graph_execution, 5);
  EXPECT_EQ(event.graph_template, 0);
  EXPECT_NE(event.presence & static_cast<std::uint32_t>(timeline::Presence::GraphExecution), 0U);
  EXPECT_EQ(event.presence & static_cast<std::uint32_t>(timeline::Presence::GraphTemplate), 0U);
}
