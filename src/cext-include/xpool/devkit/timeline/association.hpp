#pragma once

/// \file xpool/devkit/timeline/association.hpp
/// \brief Allocation-free assembly of the C0 Transport/Fabric entry relation.

#include <cstdint>
#include <limits>

#include <xpool/devkit/timeline/event.hpp>
#include <xpool/devkit/timeline/source.hpp>
#include <xpool/fabric/association.hpp>
#include <xpool/macros.hpp>

namespace xpool::devkit::timeline {

/// Recording facts supplied by the admitted Fabric observation owner at entry.
/// This value borrows no storage and allocates no identities. Metadata setup
/// establishes Run, source membership, Endpoint pairing and PE membership.
struct AssociationRecordingFacts {
  /// Actual admitted AtnAgent Device source; its Producer owns the Endpoint.
  BatchSource source{};
  /// Registered Generation of this Fabric source's execution.
  std::uint64_t generation = 0;
  /// Source-clock timestamp of entry; zero is a valid observation.
  std::uint64_t raw_time_ns = 0;
};

/// Assemble event 450 from copied entry facts and the actual recording owner.
/// Returns false for absent/conflicting identity, a mismatched source domain,
/// invalid Submission or an unrepresentable rank/PE, leaving output unchanged.
/// Success replaces output completely; event_sequence remains zero until the
/// existing source commits under its reservation token. The caller owns quality
/// accounting, and must never submit output after a false result. This function
/// reads no mailbox, reserves no Event, and provides no publication/completion
/// evidence. The listener supplies the registered source and generation only
/// after its current prepared Submission matches the callback's InvocationKey.
XPOOL_HOST_DEVICE_FN inline bool
make_association_event(const xpool::hooks::FabricAtnAgentAssociationEvent::Context &context,
                       const AssociationRecordingFacts &recording, Event &output) noexcept {
  const auto &operation = context.operation;
  if (operation.status != xpool::transport::OperationStatus::Available || operation.sequence == 0 ||
      operation.endpoint_owner == 0 || operation.endpoint_sequence == 0 || operation.generation == 0 ||
      recording.source.producer == 0 || recording.source.clock_domain_id == 0 || recording.generation == 0 ||
      operation.endpoint_owner != recording.source.producer || operation.generation != recording.generation ||
      context.pe < 0 || context.instance_rank > std::numeric_limits<std::uint32_t>::max() ||
      context.submission.validate() != xpool::ffn::ResultCode::Ok) {
    return false;
  }

  const auto &submission = context.submission;
  output = Event{
      .raw_time_ns = recording.raw_time_ns,
      .clock_domain_id = recording.source.clock_domain_id,
      .kind = 450,
      .presence = 0x30e27,
      .generation = recording.generation,
      .endpoint_owner = operation.endpoint_owner,
      .endpoint_sequence = operation.endpoint_sequence,
      .operation_sequence = operation.sequence,
      .instance_index = submission.key.instance_index,
      .invocation_sequence = submission.key.invocation_sequence,
      .layer_ordinal = submission.layer_ordinal,
      .payload_rows = submission.payload_rows,
      .dp_rank_payload_rows = submission.dp_rank_payload_rows,
      .forward_mode = static_cast<std::uint32_t>(submission.forward_mode),
      .output_requirement = static_cast<std::uint32_t>(submission.output_requirement),
      .dp_row_layout = static_cast<std::uint32_t>(submission.dp_row_layout),
      .role = 2,
      .instance_rank = static_cast<std::uint32_t>(context.instance_rank),
      .pe = context.pe,
  };
  return true;
}

} // namespace xpool::devkit::timeline
