#pragma once

/// \file xpool/devkit/timeline/detail/eventslots.hpp
/// \brief Per-source Event slot ownership shared by Host and CUDA implementations.

#include <atomic>
#include <span>

#if defined(__CUDACC__)
#include <cuda/atomic>
#endif

#include <xpool/devkit/timeline/buffer.hpp>
#include <xpool/macros.hpp>

namespace xpool::devkit::timeline {
class DeviceEventSource;

namespace detail {

#if defined(__CUDA_ARCH__)
using SlotAtomic = cuda::atomic_ref<std::uint64_t, cuda::thread_scope_device>;
namespace slot_order = cuda;
#else
using SlotAtomic = std::atomic_ref<std::uint64_t>;
namespace slot_order = std;
#endif

/// Installation and retirement keep all storage alive throughout every call and held copy.
class EventSlots {
  friend class ::xpool::devkit::timeline::DeviceEventSource;

public:
  /// Checked Host binding for existing, initialized disjoint storage.
  EventSlots(std::span<Event> events, std::span<SlotControl> slots, SlotPoolState &state);
  struct HostCounts {
    std::uint64_t reserved;
    bool stopped;
    bool identity_exhausted;
  };
  /// Cold Host occupancy. Transient or invalid ownership rejects a quiescent observation.
  HostCounts quiescent_counts() const;
  // The source gate has already admitted this attempt before concurrent stop.
  XPOOL_HOST_DEVICE_FN ReserveResult reserve_admitted(std::uint64_t sequence) const {
    auto index = static_cast<std::size_t>((sequence - 1) % capacity_);
    for (auto inspected = std::size_t{0}; inspected < capacity_; ++inspected) {
      auto &slot = slots_[index];
      const auto previous = SlotAtomic{slot.ownership}.fetch_or(std::uint64_t{1}, slot_order::memory_order_acquire);
      if (phase_of(previous) == Phase::Free) {
        const auto generation = previous >> 4;
        SlotAtomic{slot.event_sequence}.store(sequence, slot_order::memory_order_relaxed);
        SlotAtomic{slot.ownership}.store(ownership(generation, Phase::Reserved), slot_order::memory_order_release);
        return {.status = ReserveStatus::Reserved,
                .token = {.slot = index, .slot_generation = generation, .event_sequence = sequence}};
      }
      index = index + 1 == capacity_ ? 0 : index + 1;
    }
    return {.status = ReserveStatus::Full};
  }

  /// Claim one generation before copying the complete Event and release-publish
  /// its completion. The issued token supplies event_sequence. Input stays
  /// immutable until the writing thread finishes the copy.
  XPOOL_HOST_DEVICE_FN CommitStatus commit(WriteToken token, const Event &event) const {
    if (!matches(token)) {
      return CommitStatus::StaleToken;
    }
    auto expected = ownership(token.slot_generation, Phase::Reserved);
    auto &slot = slots_[token.slot];
    if (!SlotAtomic{slot.ownership}.compare_exchange_strong(expected, ownership(token.slot_generation, Phase::Writing),
                                                            slot_order::memory_order_acq_rel,
                                                            slot_order::memory_order_acquire)) {
      return committed(expected, token.slot_generation) ? CommitStatus::AlreadyCommitted : CommitStatus::StaleToken;
    }
    events_[token.slot] = event;
    events_[token.slot].event_sequence = token.event_sequence;
    SlotAtomic{slot.ownership}.store(ownership(token.slot_generation, Phase::Committed),
                                     slot_order::memory_order_release);
    return CommitStatus::Committed;
  }

  /// Retire an uncommitted reservation once. A generation that has claimed
  /// commit remains immutable and cannot be abandoned or overwritten.
  XPOOL_HOST_DEVICE_FN AbandonStatus abandon(WriteToken token) const {
    if (!matches(token)) {
      return AbandonStatus::StaleToken;
    }
    auto expected = ownership(token.slot_generation, Phase::Reserved);
    if (!SlotAtomic{slots_[token.slot].ownership}.compare_exchange_strong(
            expected, ownership(token.slot_generation, Phase::Recycling), slot_order::memory_order_acq_rel,
            slot_order::memory_order_acquire)) {
      return committed(expected, token.slot_generation) ? AbandonStatus::AlreadyCommitted : AbandonStatus::StaleToken;
    }
    recycle(token.slot, token.slot_generation);
    return AbandonStatus::Abandoned;
  }

  /// Acquire one immutable committed generation, skipping all pending holes.
  /// A successful result holds Copying ownership until explicit release.
  XPOOL_HOST_DEVICE_FN ReadResult try_acquire() const {
    if (capacity_ == 0) {
      return {};
    }
    const auto cursor = SlotAtomic{state_.consume_cursor}.fetch_add(std::uint64_t{1}, slot_order::memory_order_relaxed);
    auto index = static_cast<std::size_t>(cursor % capacity_);
    for (auto inspected = std::size_t{0}; inspected < capacity_; ++inspected) {
      const auto result = try_acquire_at(index);
      if (result.acquired) {
        return result;
      }
      index = index + 1 == capacity_ ? 0 : index + 1;
    }
    return {};
  }

  /// Inspect one candidate in a process driver's bounded scan. A single
  /// atomic claim grants immutable Copying ownership; invalid/occupied slots
  /// return empty. This avoids repeated full scans while packing a batch.
  XPOOL_HOST_DEVICE_FN ReadResult try_acquire_at(std::size_t index) const {
    if (index >= capacity_) {
      return {};
    }
    auto &slot = slots_[index];
    auto word = SlotAtomic{slot.ownership};
    auto expected = word.load(slot_order::memory_order_acquire);
    const auto generation = expected >> 4;
    if (phase_of(expected) == Phase::Committed &&
        word.compare_exchange_strong(expected, ownership(generation, Phase::Copying), slot_order::memory_order_acq_rel,
                                     slot_order::memory_order_acquire)) {
      const auto sequence = SlotAtomic{slot.event_sequence}.load(slot_order::memory_order_relaxed);
      return {.acquired = true,
              .token = {.slot = index, .slot_generation = generation, .event_sequence = sequence},
              .event = &events_[index]};
    }
    return {};
  }

  /// Retire read ownership only after every payload read and asynchronous copy
  /// has completed. Submission or timeout is not completion. A management
  /// kernel calls this after the Collector observes its D2H completion event.
  XPOOL_HOST_DEVICE_FN ReleaseStatus release(ReadToken token) const {
    const auto write = WriteToken{token.slot, token.slot_generation, token.event_sequence};
    if (!matches(write)) {
      return ReleaseStatus::StaleToken;
    }
    auto expected = ownership(token.slot_generation, Phase::Copying);
    if (!SlotAtomic{slots_[token.slot].ownership}.compare_exchange_strong(
            expected, ownership(token.slot_generation, Phase::Recycling), slot_order::memory_order_acq_rel,
            slot_order::memory_order_acquire)) {
      return (expected >> 4) == token.slot_generation ? ReleaseStatus::NotAcquired : ReleaseStatus::StaleToken;
    }
    recycle(token.slot, token.slot_generation);
    return ReleaseStatus::Released;
  }

private:
  /// Device binding uses the geometry supplied by the owning Source.
  XPOOL_HOST_DEVICE_FN EventSlots(Event *events, SlotControl *slots, std::size_t count, SlotPoolState &state)
      : events_(events), slots_(slots), capacity_(count), state_(state) {}
  enum class Phase : std::uint64_t {
    Free = 0,
    Initializing = 1,
    Reserved = 3,
    Writing = 5,
    Committed = 7,
    Copying = 9,
    Recycling = 11,
    Retired = 13,
  };
  static constexpr std::uint64_t generation_exhausted = 2;

  XPOOL_HOST_DEVICE_FN static std::uint64_t ownership(std::uint64_t generation, Phase phase) {
    return (generation << 4) | static_cast<std::uint64_t>(phase);
  }
  XPOOL_HOST_DEVICE_FN static Phase phase_of(std::uint64_t value) {
    return static_cast<Phase>(value & std::uint64_t{15});
  }
  XPOOL_HOST_DEVICE_FN static bool committed(std::uint64_t value, std::uint64_t generation) {
    const auto phase = phase_of(value);
    return (value >> 4) == generation &&
           (phase == Phase::Writing || phase == Phase::Committed || phase == Phase::Copying);
  }
  XPOOL_HOST_DEVICE_FN bool matches(WriteToken token) const {
    return token.slot < capacity_ && token.slot_generation != 0 && token.slot_generation <= kSlotGenerationLimit &&
           token.event_sequence != 0 &&
           SlotAtomic{slots_[token.slot].event_sequence}.load(slot_order::memory_order_relaxed) == token.event_sequence;
  }
  XPOOL_HOST_DEVICE_FN void recycle(std::size_t slot, std::uint64_t generation) const {
    auto word = SlotAtomic{slots_[slot].ownership};
    if (generation == kSlotGenerationLimit) {
      word.store(ownership(generation, Phase::Retired), slot_order::memory_order_release);
      SlotAtomic{state_.stopped}.fetch_or(generation_exhausted, slot_order::memory_order_release);
    } else {
      word.store(ownership(generation + 1, Phase::Free), slot_order::memory_order_release);
    }
  }

  Event *events_;
  SlotControl *slots_;
  std::size_t capacity_;
  SlotPoolState &state_;
};

} // namespace detail
} // namespace xpool::devkit::timeline
