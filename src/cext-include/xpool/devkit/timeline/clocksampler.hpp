#pragma once

/// \file xpool/devkit/timeline/clocksampler.hpp
/// \brief Bounded asynchronous Host/Device clock sampling.

#include <chrono>
#include <memory>
#include <optional>

#include <cuda_runtime_api.h>

#include <xpool/devkit/timeline/hostchannel.hpp>

namespace xpool::devkit::timeline {

/// Schedule attempts independently of the Collector's completion polling rate.
class ClockSchedule {
public:
  /// Monotonic clock for scheduling.
  using Clock = std::chrono::steady_clock;
  /// Outcome of one periodic scheduling check.
  enum class Decision {
    Wait,     ///< The next opportunity is still in the future.
    Submit,   ///< A new attempt can use the retired slot.
    SkipBusy, ///< The slot remains in use.
  };
  /// Consume at most one due opportunity, without backfilling missed ticks.
  Decision periodic(Clock::time_point now, std::chrono::milliseconds cadence, bool pending) {
    if (previous_ && std::chrono::duration_cast<std::chrono::milliseconds>(now - *previous_) < cadence)
      return Decision::Wait;
    previous_ = now;
    return pending ? Decision::SkipBusy : Decision::Submit;
  }

private:
  std::optional<Clock::time_point> previous_;
};

/// The Collector is the only caller after registration. Its service retains
/// this owner until every submitted CUDA operation has retired.
class ClockSampler {
public:
  /// Monotonic clock for scheduling and deadlines.
  using Clock = std::chrono::steady_clock;

  /// Admit fixed readout storage and create the dedicated CUDA handles.
  ClockSampler(std::shared_ptr<MemoryBudget> host, std::shared_ptr<MemoryBudget> device, BatchSource source,
               std::uint64_t device_clock, int ordinal);
  /// Release storage after the Collector has proved CUDA retirement.
  ~ClockSampler();
  ClockSampler(const ClockSampler &) = delete;
  ClockSampler &operator=(const ClockSampler &) = delete;

  /// Advance asynchronous work. A closing sampler returns true when it no
  /// longer needs the Host Source, independently of CUDA retirement.
  bool tick(HostChannel &channel, std::chrono::milliseconds cadence, bool closing, bool aborting,
            Clock::time_point close_deadline);
  /// Queue and confirm Device storage release on the private Stream after the last attempt.
  bool retire_device();
  /// Whether submitted CUDA work still needs a retirement proof.
  bool pending() const noexcept { return pending_; }
  /// Registered Host publishing Source.
  BatchSource source() const noexcept { return source_; }

  struct Rollback {
    std::uint64_t attempt;
    std::uint64_t previous;
    std::uint64_t current;
  };
  std::optional<Rollback> rollback() const noexcept { return rollback_; }
  std::uint64_t device_clock() const noexcept { return device_clock_; }

private:
  enum class Failure : std::uint64_t { Enqueue = 1, Completion, Timeout, Shutdown };
  void submit(HostChannel &channel, Clock::time_point now);
  void poll(HostChannel &channel, Clock::time_point deadline, Failure expiry, bool aborting);
  void publish(HostChannel &channel, std::uint64_t time, std::optional<Failure> failure);
  void release();

  BatchSource source_;
  std::uint64_t device_clock_;
  int ordinal_;
  std::shared_ptr<MemoryBudget> host_budget_;
  std::shared_ptr<MemoryBudget> device_budget_;
  MemoryBudget::Reservation device_charge_;
  MemoryBudget::Reservation host_charge_;
  cudaStream_t stream_ = nullptr;
  cudaEvent_t copied_ = nullptr;
  std::uint64_t *device_readout_ = nullptr;
  std::uint64_t *host_readout_ = nullptr;
  AttemptSequence sequence_;
  std::uint64_t attempt_ = 0;
  std::uint64_t before_ = 0;
  std::optional<std::uint64_t> previous_;
  std::optional<Rollback> rollback_;
  ClockSchedule schedule_;
  Clock::time_point submitted_{};
  bool pending_ = false;
  bool event_recorded_ = false;
  bool reported_ = false;
  bool final_attempt_ = false;
  bool stopped_ = false;
  bool retirement_uncertain_ = false;
};

} // namespace xpool::devkit::timeline
