#pragma once

/// \file xpool/devkit/timeline/graphidentity.hpp
/// \brief Serialized allocation of disjoint C0 Graph execution identities.

#include <cstdint>

#include <xpool/macros.hpp>

namespace xpool::devkit::timeline {

/// Allocation authority, independent of the Producer recording an Event.
enum class GraphExecutionDomain { Host, Device };

/// One Graph owner's serialized execution counter in one domain. The actual
/// owner serializes every call, including Device calls across Lanes. This value
/// does not provide atomics, Stream ordering, registration or capacity admission.
/// Template identities use the existing full-width AttemptSequence separately.
class GraphExecutionSequence {
public:
  /// Device identities set this bit and carry a positive local counter.
  static constexpr std::uint64_t device_bit = std::uint64_t{1} << 63;
  /// Maximum local counter in either disjoint execution domain.
  static constexpr std::uint64_t counter_limit = device_bit - 1;

  /// Initialize before any use, optionally after a retained local counter.
  /// Out-of-range retained counters remain exhausted; this is not recovery
  /// from a process restart. The registered owner must not recreate/reset it.
  XPOOL_HOST_DEVICE_FN explicit constexpr GraphExecutionSequence(GraphExecutionDomain domain,
                                                                 std::uint64_t retained_counter = 0) noexcept
      : domain_(domain), counter_(retained_counter) {}
  GraphExecutionSequence(const GraphExecutionSequence &) = delete;
  GraphExecutionSequence &operator=(const GraphExecutionSequence &) = delete;

  /// Allocate independently of Event or Context capacity. Zero means unavailable
  /// after exhaustion; the counter never wraps and production must continue.
  XPOOL_HOST_DEVICE_FN constexpr std::uint64_t try_next() noexcept {
    if (counter_ >= counter_limit)
      return 0;
    ++counter_;
    return domain_ == GraphExecutionDomain::Device ? device_bit | counter_ : counter_;
  }
  /// Read only while serialized with allocation, never as a live Device sample.
  XPOOL_HOST_DEVICE_FN constexpr bool exhausted() const noexcept { return counter_ >= counter_limit; }

private:
  const GraphExecutionDomain domain_;
  std::uint64_t counter_;
};

} // namespace xpool::devkit::timeline
