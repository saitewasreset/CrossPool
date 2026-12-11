#pragma once

/// \file xpool/devkit/timeline/poollayout.hpp
/// \brief Internal sizing for Host event slots and delivery batches.

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <limits>
#include <stdexcept>

#include <xpool/devkit/timeline/event.hpp>
#include <xpool/utils/layout.hpp>

/// \cond INTERNAL
namespace xpool::devkit::timeline::detail {

inline std::size_t pool_product(std::size_t count, std::size_t size) {
  if (size != 0 && count > std::numeric_limits<std::size_t>::max() / size)
    throw std::overflow_error("xpool pool size multiplication overflows");
  return count * size;
}

template <typename Layout, typename Control, typename State>
Layout pool_layout(std::size_t count, std::size_t events_per_entry, std::size_t alignment) {
  if (!std::has_single_bit(alignment) || alignment < std::max({alignof(Event), alignof(Control), alignof(State)}))
    throw std::invalid_argument("xpool pool allocation alignment is invalid");
  using xpool::utils::layout::LayoutRegionSpec;
  try {
    const auto regions =
        std::array{LayoutRegionSpec::array<Event>("events", pool_product(count, events_per_entry)),
                   LayoutRegionSpec::array<Control>("control", count), LayoutRegionSpec::object<State>("state")};
    const auto plan = xpool::utils::layout::LayoutPlan{regions, alignment};
    return {.event_bytes = plan[0].bytes,
            .control_offset = plan[1].offset,
            .control_bytes = plan[1].bytes,
            .state_offset = plan[2].offset,
            .state_bytes = plan[2].bytes,
            .total_bytes = plan.total_bytes};
  } catch (const c10::Error &error) {
    throw std::overflow_error(error.what_without_backtrace());
  }
}

} // namespace xpool::devkit::timeline::detail
/// \endcond
