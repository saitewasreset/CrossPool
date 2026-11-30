#include <xpool/devkit/timeline/buffer.hpp>

#include <algorithm>
#include <atomic>
#include <stdexcept>

#include <xpool/devkit/timeline/detail/eventslots.hpp>
#include <xpool/devkit/timeline/poollayout.hpp>

namespace xpool::devkit::timeline {

namespace {

bool overlaps(const void *first, std::size_t first_bytes, const void *second, std::size_t second_bytes) {
  const auto left = reinterpret_cast<std::uintptr_t>(first);
  const auto right = reinterpret_cast<std::uintptr_t>(second);
  return left <= right ? right - left < first_bytes : left - right < second_bytes;
}

static_assert(std::atomic_ref<std::uint64_t>::is_always_lock_free);
static_assert(alignof(SlotControl) >= std::atomic_ref<std::uint64_t>::required_alignment);
static_assert(alignof(SlotPoolState) >= std::atomic_ref<std::uint64_t>::required_alignment);

} // namespace

detail::EventSlots::EventSlots(std::span<Event> events, std::span<SlotControl> slots, SlotPoolState &state)
    : EventSlots(events.data(), slots.data(), slots.size(), state) {
  if (events.empty() || events.size() != slots.size()) {
    throw std::invalid_argument("xpool slot pool requires equal nonempty event and control spans");
  }
  const auto event_bytes = detail::pool_product(events.size(), sizeof(Event));
  const auto control_bytes = detail::pool_product(slots.size(), sizeof(SlotControl));
  if (overlaps(events.data(), event_bytes, slots.data(), control_bytes) ||
      overlaps(events.data(), event_bytes, &state, sizeof(state)) ||
      overlaps(slots.data(), control_bytes, &state, sizeof(state))) {
    throw std::invalid_argument("xpool slot pool storage regions overlap");
  }
  if (state.consume_cursor != 0 || state.stopped != 0 || std::ranges::any_of(slots, [](const auto &slot) {
        return phase_of(slot.ownership) != Phase::Free || (slot.ownership >> 4) == 0 || slot.event_sequence != 0;
      })) {
    throw std::invalid_argument("xpool slot pool requires initialized free controls and zero scheduling state");
  }
}

detail::EventSlots::HostCounts detail::EventSlots::quiescent_counts() const {
  auto result = HostCounts{};
  const auto stop_flags = std::atomic_ref{state_.stopped}.load(std::memory_order_acquire);
  result.stopped = stop_flags != 0;
  result.identity_exhausted = (stop_flags & generation_exhausted) != 0;
  for (const auto &slot : std::span{slots_, capacity_}) {
    switch (phase_of(slot.ownership)) {
    case Phase::Reserved:
      ++result.reserved;
      break;
    case Phase::Free:
    case Phase::Committed:
    case Phase::Copying:
    case Phase::Retired:
      break;
    default:
      throw std::logic_error("xpool slot pool occupancy requires quiescent calls");
    }
  }
  return result;
}

SlotPoolLayout SlotPoolLayout::for_capacity(std::size_t capacity, std::size_t allocation_alignment) {
  if (capacity == 0)
    throw std::invalid_argument("xpool slot pool requires positive capacity");
  return detail::pool_layout<SlotPoolLayout, SlotControl, SlotPoolState>(capacity, 1, allocation_alignment);
}

} // namespace xpool::devkit::timeline
