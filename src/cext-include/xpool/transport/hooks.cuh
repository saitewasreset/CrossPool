#pragma once

/// \file xpool/transport/hooks.cuh
/// \brief Device extension points owned by Transport execution.

#include <cstddef>

#include <xpool/devkit/timeline/graphcontext.hpp>
#include <xpool/ffn.hpp>
#include <xpool/transport/arena.hpp>
#include <xpool/transport/hooks.hpp>
#include <xpool/transport/protocol.hpp>

namespace xpool::hooks {

/// Device context for one Instance-side Transport protocol observation.
struct TransportInstanceProtocolEvent::Context {
  /// Process-local Transport arena.
  xpool::transport::ArenaView arena;
  /// Protocol transition being observed.
  Kind kind;
  /// Live payload rows for row-dependent transitions.
  std::size_t payload_rows = 0;
  /// Kernel-owned request facts at staging start and after acknowledgement.
  const xpool::transport::RequestMetadata *request = nullptr;
  /// Result code for ResultObserved and Closed; otherwise the sentinel default.
  xpool::ffn::ResultCode result_code{xpool::ffn::ResultCode::ProtocolMismatch};
  /// Identity copied at successful Claim; stable after acknowledgement/reuse.
  xpool::transport::OperationFact operation{};
  /// Device-resolved execution copied at Claim and retained through acknowledgement.
  xpool::devkit::timeline::GraphExecutionFact graph{};
};

/// Device context for one AtnAgent-side Transport protocol observation.
struct TransportAtnAgentProtocolEvent::Context {
  /// Process-local Transport arena.
  xpool::transport::ArenaView arena;
  /// Protocol transition being observed.
  Kind kind;
  /// Live payload rows for row-dependent transitions.
  std::size_t payload_rows = 0;
  /// Request metadata for RequestObserved; otherwise null.
  const xpool::transport::RequestMetadata *request = nullptr;
  /// Result code for ResultPublished; otherwise the sentinel default.
  xpool::ffn::ResultCode result_code{xpool::ffn::ResultCode::ProtocolMismatch};
  /// Identity copied at Published before validation or result publication.
  xpool::transport::OperationFact operation{};
};

} // namespace xpool::hooks
