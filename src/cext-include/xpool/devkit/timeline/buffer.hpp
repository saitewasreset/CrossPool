#pragma once

/// \file xpool/devkit/timeline/buffer.hpp
/// \brief Event slot storage and checked allocation geometry.

#include <cstddef>
#include <cstdint>

#include <xpool/devkit/timeline/event.hpp>

namespace xpool::devkit::timeline {

/// Private slot generations reserve four ownership bits. Exhausting this
/// representation stops the pool; it never reduces the Event sequence range.
inline constexpr std::uint64_t kSlotGenerationLimit = (std::uint64_t{1} << 60) - 1;

/// Caller-owned Host control. Initialize before construction; all subsequent
/// access goes through the pool until producers and copy owners retire.
struct alignas(8) SlotControl {
  /// Private packed generation and phase; first generation starts Free.
  std::uint64_t ownership = std::uint64_t{1} << 4;
  /// Attempt identity installed before the reservation token is returned.
  std::uint64_t event_sequence = 0;
};

/// Caller-owned Host scheduling state. Cursor wrap is harmless; it is never an
/// event identity. A stopped pool still permits existing owners to finish.
struct alignas(8) SlotPoolState {
  /// Rotating scan origin; unsigned wrap carries no identity semantics.
  std::uint64_t consume_cursor = 0;
  /// Private stop-reason flags, accessed atomically during service.
  std::uint64_t stopped = 0;
};

/// Single-allocation geometry in bytes, derived from actual sizes and alignment.
/// This accounts only for the slot pool, not process collection or export.
struct SlotPoolLayout {
  /// Byte count of Event storage beginning at allocation offset zero.
  std::size_t event_bytes;
  /// Aligned beginning of the slot control region.
  std::size_t control_offset;
  /// Actual bytes occupied by all controls.
  std::size_t control_bytes;
  /// Aligned beginning of shared scheduling state.
  std::size_t state_offset;
  /// Actual bytes occupied by scheduling state.
  std::size_t state_bytes;
  /// Complete requested allocation, including all layout padding.
  std::size_t total_bytes;
  /// Size a fixed Event pool with checked capacity, offsets and final alignment.
  /// \throws std::invalid_argument for invalid capacity/alignment and std::overflow_error for size overflow.
  static SlotPoolLayout for_capacity(std::size_t capacity, std::size_t allocation_alignment = 256);
};

} // namespace xpool::devkit::timeline
