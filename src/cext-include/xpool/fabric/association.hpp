#pragma once

/// \file xpool/fabric/association.hpp
/// \brief Copied Transport-to-Fabric facts at actual Submission preparation.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <xpool/fabric/protocol.hpp>
#include <xpool/hooks/registry.hpp>
#include <xpool/transport/observation.hpp>

#if defined(__CUDACC__)
#include <xpool/hooks/registry.cuh>
#endif

namespace xpool::hooks {

/// Observes a validated Transport request's real Fabric Submission. The
/// production owner calls this Point on thread zero after filling Submission,
/// before SubmissionPrepared and publication. Unavailable observation identity
/// still permits production execution. Observers preserve that missing evidence.
struct FabricAtnAgentAssociationEvent final : DeviceObservePoint {
  /// All facts are values copied at entry; observers may copy them into an
  /// Event during dispatch. Retaining the address of this Context is invalid.
  struct Context {
    /// P01 identity copied after Published, before mailbox reuse.
    xpool::transport::OperationFact operation{};
    /// Actual validated contribution, including the production InvocationKey.
    xpool::fabric::Submission submission{};
    /// Transport Instance rank; checked against the wire width by the adapter.
    std::size_t instance_rank = 0;
    /// Current AtnAgent's generation-scoped PE, distinct from Instance rank.
    std::int32_t pe = 0;
  };

#if defined(__CUDACC__)
  /// Dispatch matching Device observers synchronously on the calling thread.
  XPOOL_DEVICE_HOOK_POINT(FabricAtnAgentAssociationEvent);
#endif
};

static_assert(std::is_trivially_copyable_v<FabricAtnAgentAssociationEvent::Context>);

} // namespace xpool::hooks
