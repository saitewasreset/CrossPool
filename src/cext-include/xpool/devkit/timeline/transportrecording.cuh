#pragma once

/// \file xpool/devkit/timeline/transportrecording.cuh
/// \brief Bounded Transport recording on the existing Device Source.

#include <cuda/atomic>

#include <xpool/devkit/timeline/collection.cuh>
#include <xpool/devkit/timeline/transportevent.hpp>

namespace xpool::devkit::timeline {

enum class TransportDiagnostic : std::uint64_t {
  MissingRequest = 1U << 0,
  IdentityMismatch = 1U << 1,
  InvalidFacts = 1U << 2,
  CommitFailed = 1U << 3,
};

/// A retiring kernel may report an acknowledgement diagnostic after reuse.
XPOOL_DEVICE_FN inline void record_transport_diagnostic(TransportRecordingEndpoint &endpoint,
                                                        TransportDiagnostic diagnostic) {
  cuda::atomic_ref{endpoint.diagnostics}.fetch_or(static_cast<std::uint64_t>(diagnostic), cuda::memory_order_relaxed);
}

XPOOL_DEVICE_FN inline void commit_transport_event(BufferView view, TransportRecordingEndpoint &endpoint, Event event) {
  const auto reservation = try_reserve_device(view);
  if (reservation.status == ReserveStatus::Reserved &&
      commit_device(view, reservation.token, event) != CommitStatus::Committed)
    record_transport_diagnostic(endpoint, TransportDiagnostic::CommitFailed);
}

/// The serialized protocol owner calls this once at each actual Hook. Current
/// facts and original operation counts advance even after an event is lost.
/// It never waits, allocates memory, or issues a second Operation identity.
XPOOL_DEVICE_FN inline void record_transport_event(TransportRecordingView view, TransportRecordingEndpoint &endpoint,
                                                   xpool::hooks::TransportProtocolEventKind kind,
                                                   const xpool::transport::OperationFact &operation,
                                                   const xpool::transport::RequestMetadata *request, std::uint64_t rows,
                                                   xpool::ffn::ResultCode result, std::uint64_t time_ns,
                                                   GraphExecutionFact graph = {}) {
  if (!detail::valid(view.buffer) || endpoint.endpoint_owner == 0)
    return;
  using Kind = xpool::hooks::TransportProtocolEventKind;
  const auto begin = endpoint.role == 1 ? kind == Kind::RequestStagingStarted : kind == Kind::RequestObserved;
  if (kind == Kind::ResultAcknowledged) {
    // Do not touch Endpoint current facts after the mailbox releases the next Claim.
    auto event = Event{};
    if (request && make_transport_acknowledgement(endpoint, view.buffer.source, operation, *request, rows, result,
                                                  time_ns, event, graph))
      commit_transport_event(view.buffer, endpoint, event);
    else
      record_transport_diagnostic(endpoint, TransportDiagnostic::InvalidFacts);
    return;
  }

  auto &current = endpoint.current;
  if (begin) {
    current = {};
    if (!request) {
      record_transport_diagnostic(endpoint, TransportDiagnostic::MissingRequest);
      return;
    }
    current.operation = operation;
    current.graph = graph;
    current.request = *request;
    current.payload_rows = rows;
  }
  if (operation.status != xpool::transport::OperationStatus::Available || operation.sequence == 0 ||
      operation.sequence != current.operation.sequence ||
      operation.endpoint_owner != current.operation.endpoint_owner ||
      operation.endpoint_sequence != current.operation.endpoint_sequence ||
      operation.generation != current.operation.generation) {
    record_transport_diagnostic(endpoint, TransportDiagnostic::IdentityMismatch);
    if (operation.status == xpool::transport::OperationStatus::IdentityExhausted)
      detail::source(view.buffer).stop_identity_exhausted();
    return;
  }
  current.observe_result(kind, result);
  auto event = Event{};
  if (!make_transport_event(endpoint, view.buffer.source, kind, time_ns, event)) {
    record_transport_diagnostic(endpoint, TransportDiagnostic::InvalidFacts);
  } else {
    commit_transport_event(view.buffer, endpoint, event);
  }
  if (kind == Kind::ResultPublished || kind == Kind::Closed)
    current = {};
}

} // namespace xpool::devkit::timeline
