#include <xpool/devkit/adapters.cuh>
#include <xpool/devkit/timeline/association.hpp>
#include <xpool/devkit/timeline/fabricrecording.cuh>

namespace xpool::devkit::association_observer {

XPOOL_DEVICE_HOOK_FN(xpool::hooks::FabricAtnAgentAssociationEvent, DeviceAdapter::observe, context) {
  const auto view = timeline::fabric_recording_view();
  const auto facts = timeline::fabric_recording_facts(view, context.submission.key);
  switch (facts.status) {
  case timeline::FabricRecordingStatus::Disabled:
  case timeline::FabricRecordingStatus::Stopped:
    return;
  case timeline::FabricRecordingStatus::Unavailable:
    timeline::record_fabric_diagnostic(view, context.submission.key.instance_index >= view.instance_count ||
                                                     context.submission.validate() != xpool::ffn::ResultCode::Ok
                                                 ? timeline::FabricDiagnostic::InvalidFacts
                                                 : timeline::FabricDiagnostic::MissingTrace);
    return;
  case timeline::FabricRecordingStatus::Ready:
    break;
  }

  const auto &operation = context.operation;
  switch (operation.status) {
  case xpool::transport::OperationStatus::Unavailable:
  case xpool::transport::OperationStatus::IdentityExhausted:
    timeline::record_fabric_diagnostic(view, timeline::FabricDiagnostic::MissingOperation);
    return;
  case xpool::transport::OperationStatus::Conflict:
    timeline::record_fabric_diagnostic(view, timeline::FabricDiagnostic::ConflictingOperation);
    return;
  case xpool::transport::OperationStatus::Available:
    break;
  default:
    timeline::record_fabric_diagnostic(view, timeline::FabricDiagnostic::InvalidFacts);
    return;
  }
  // Available with a zero identity is malformed, not a different Source.
  if (operation.sequence == 0 || operation.endpoint_owner == 0 || operation.endpoint_sequence == 0 ||
      operation.generation == 0 || context.pe < 0) {
    timeline::record_fabric_diagnostic(view, timeline::FabricDiagnostic::InvalidFacts);
    return;
  }
  if (operation.endpoint_owner != facts.buffer.source.producer || operation.generation != facts.generation ||
      context.pe != facts.pe) {
    timeline::record_fabric_diagnostic(view, timeline::FabricDiagnostic::SourceMismatch);
    return;
  }

  auto event = timeline::Event{};
  if (!timeline::make_association_event(context,
                                        {.source = facts.buffer.source,
                                         .generation = facts.generation,
                                         .raw_time_ns = timeline::fabric_recording_time()},
                                        event)) {
    timeline::record_fabric_diagnostic(view, timeline::FabricDiagnostic::InvalidFacts);
    return;
  }
  // Assembly completes before reservation. Full/stop/token outcomes belong
  // to the Source; a rejected commit must not be retried or abandoned again.
  const auto reserved = timeline::try_reserve_device(facts.buffer);
  if (reserved.status == timeline::ReserveStatus::Reserved &&
      timeline::commit_device(facts.buffer, reserved.token, event) != timeline::CommitStatus::Committed)
    timeline::record_fabric_diagnostic(view, timeline::FabricDiagnostic::CommitFailure);
}

} // namespace xpool::devkit::association_observer
