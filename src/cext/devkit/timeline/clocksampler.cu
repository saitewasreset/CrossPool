#include <xpool/devkit/timeline/clocksampler.hpp>

#include <algorithm>
#include <ctime>
#include <limits>

#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Logging.h>

#include <xpool/devkit/timeline/contract.hpp>
#include <xpool/devkit/timeline/identity.hpp>
#include <xpool/utils/time.cuh>

namespace xpool::devkit::timeline {
namespace {
constexpr auto sample_timeout = std::chrono::seconds{1};

__global__ void read_clock(std::uint64_t *output) { *output = xpool::utils::time::now(); }

std::uint64_t host_time(std::uint64_t producer) {
  timespec time{};
  if (::clock_gettime(CLOCK_MONOTONIC, &time) != 0)
    throw CollectionError(CollectionErrorCode::Io, producer, "sampling CLOCK_MONOTONIC read failed");
  return static_cast<std::uint64_t>(time.tv_sec) * 1000000000ULL + static_cast<std::uint64_t>(time.tv_nsec);
}

void check(cudaError_t status, std::uint64_t producer, const char *operation) {
  if (status != cudaSuccess)
    throw CollectionError(CollectionErrorCode::Allocation, producer, operation, std::nullopt,
                          cudaGetErrorString(status));
}
} // namespace

ClockSampler::ClockSampler(std::shared_ptr<MemoryBudget> host, std::shared_ptr<MemoryBudget> device, BatchSource source,
                           std::uint64_t device_clock, int ordinal)
    : source_(source), device_clock_(device_clock), ordinal_(ordinal), host_budget_(std::move(host)),
      device_budget_(std::move(device)) {
  if (!host_budget_ || !device_budget_ || ordinal < 0 || ordinal > std::numeric_limits<c10::DeviceIndex>::max() ||
      device_clock == 0)
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, source.producer,
                          "invalid sampler Device registration");
  device_charge_ = device_budget_->reserve(MemoryKind::Transfer, sizeof(*device_readout_), source.producer);
  host_charge_ = host_budget_->reserve(MemoryKind::Transfer, sizeof(*host_readout_), source.producer);
  const auto guard = c10::cuda::CUDAGuard{static_cast<c10::DeviceIndex>(ordinal_)};
  try {
    check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), source_.producer, "create sampling Stream");
    check(cudaEventCreateWithFlags(&copied_, cudaEventDisableTiming), source_.producer, "create sampling Event");
    check(cudaMalloc(&device_readout_, sizeof(*device_readout_)), source_.producer, "allocate Device sampling readout");
    check(cudaMallocHost(&host_readout_, sizeof(*host_readout_)), source_.producer, "allocate Host sampling readout");
  } catch (...) {
    release();
    throw;
  }
}

ClockSampler::~ClockSampler() {
  TORCH_INTERNAL_ASSERT(!pending_, "sampling owner destroyed before CUDA retirement");
  const auto guard = c10::cuda::CUDAGuard{static_cast<c10::DeviceIndex>(ordinal_)};
  release();
}

bool ClockSampler::retire_device() {
  if (pending_ || retirement_uncertain_)
    return false;

  // Avoid the implicit synchronization of cudaFree on legacy allocations.
  const auto guard = c10::cuda::CUDAGuard{static_cast<c10::DeviceIndex>(ordinal_)};
  auto status = cudaSuccess;
  if (device_readout_) {
    status = cudaFreeAsync(device_readout_, stream_);
    if (status == cudaSuccess)
      device_readout_ = nullptr;
  } else {
    status = cudaStreamQuery(stream_);
    if (status == cudaSuccess)
      return true;
    if (status == cudaErrorNotReady)
      return false;
  }
  if (status != cudaSuccess) {
    retirement_uncertain_ = true;
    LOG(ERROR) << "sampling Device retirement failed for Producer " << source_.producer << ": "
               << cudaGetErrorString(status);
  }
  return false;
}

void ClockSampler::release() {
  const auto report = [&](cudaError_t status) {
    if (status != cudaSuccess)
      LOG(ERROR) << "sampling resource release failed: " << cudaGetErrorString(status);
  };
  if (copied_)
    report(cudaEventDestroy(copied_));
  if (stream_)
    report(cudaStreamDestroy(stream_));
  if (device_readout_)
    report(cudaFree(device_readout_));
  if (host_readout_)
    report(cudaFreeHost(host_readout_));
}

void ClockSampler::publish(HostChannel &channel, std::uint64_t time, std::optional<Failure> failure) {
  reported_ = true;
  if (failure)
    channel.collector().record(ExternalCounter::SampleFailed);
  const auto kind = failure ? EventKind::CalibrationSampleFailed : EventKind::CalibrationSampleSucceeded;
  const auto event = Event{.raw_time_ns = time,
                           .clock_domain_id = source_.clock_domain_id,
                           .kind = static_cast<std::uint32_t>(kind),
                           .role = 5,
                           .data0 = before_,
                           .data1 = failure ? 0 : *host_readout_,
                           .data2 = failure ? static_cast<std::uint64_t>(*failure) : time,
                           .data3 = device_clock_,
                           .data4 = attempt_};
  const auto reserved = try_reserve_host(channel.buffer());
  if (reserved.status == ReserveStatus::Reserved)
    commit_host(channel.buffer(), reserved.token, event);
}

void ClockSampler::submit(HostChannel &channel, Clock::time_point now) {
  attempt_ = sequence_.try_next();
  if (!attempt_) {
    stopped_ = true;
    channel.collector().fail(StopReason::IdentityExhausted);
    return;
  }
  submitted_ = now;
  reported_ = false;
  event_recorded_ = false;
  channel.collector().record(ExternalCounter::SampleAttempted);
  before_ = host_time(source_.producer);
  pending_ = true;
  read_clock<<<1, 1, 0, stream_>>>(device_readout_);
  auto status = cudaGetLastError();
  if (status == cudaSuccess)
    status = cudaMemcpyAsync(host_readout_, device_readout_, sizeof(*host_readout_), cudaMemcpyDeviceToHost, stream_);
  if (status == cudaSuccess) {
    status = cudaEventRecord(copied_, stream_);
    event_recorded_ = status == cudaSuccess;
  }
  if (status != cudaSuccess) {
    LOG(ERROR) << "sampling submission failed for Producer " << source_.producer << ": " << cudaGetErrorString(status);
    publish(channel, host_time(source_.producer), Failure::Enqueue);
  }
}

void ClockSampler::poll(HostChannel &channel, Clock::time_point deadline, Failure expiry, bool aborting) {
  if (!reported_ && (aborting || Clock::now() >= deadline))
    publish(channel, host_time(source_.producer), expiry);

  const auto status = event_recorded_ ? cudaEventQuery(copied_) : cudaStreamQuery(stream_);
  if (status == cudaErrorNotReady)
    return;
  if (status != cudaSuccess) {
    if (!reported_) {
      LOG(ERROR) << "sampling completion failed for Producer " << source_.producer << ": "
                 << cudaGetErrorString(status);
      publish(channel, host_time(source_.producer), Failure::Completion);
    }
    return;
  }

  pending_ = false;
  if (reported_) {
    LOG(INFO) << "sampling resources recovered for Producer " << source_.producer << " attempt " << attempt_;
    return;
  }
  const auto after = host_time(source_.producer);
  const auto reading = *host_readout_;
  if (previous_ && reading < *previous_) {
    stopped_ = true;
    rollback_ = Rollback{attempt_, *previous_, reading};
    const auto run = format_identity_uuid(source_.run_id);
    LOG(ERROR) << "clock_jump Run " << std::string_view{run.data(), run.size()} << " Host Producer " << source_.producer
               << " Device clock " << device_clock_ << " attempt " << attempt_;
  }
  previous_ = reading;
  publish(channel, after, std::nullopt);
}

bool ClockSampler::tick(HostChannel &channel, std::chrono::milliseconds cadence, bool closing, bool aborting,
                        Clock::time_point close_deadline) {
  const auto guard = c10::cuda::CUDAGuard{static_cast<c10::DeviceIndex>(ordinal_)};
  auto mode = cudaStreamCaptureModeThreadLocal;
  check(cudaThreadExchangeStreamCaptureMode(&mode), source_.producer, "enter sampling capture mode");
  try {
    if (pending_) {
      const auto timeout = submitted_ + sample_timeout;
      poll(channel, std::min(timeout, close_deadline),
           aborting || close_deadline <= timeout ? Failure::Shutdown : Failure::Timeout, aborting);
    }

    const auto now = Clock::now();
    if (!aborting && !stopped_ && now < close_deadline) {
      if (closing && !pending_ && !final_attempt_) {
        final_attempt_ = true;
        submit(channel, now);
      } else if (!closing) {
        switch (schedule_.periodic(now, cadence, pending_)) {
        case ClockSchedule::Decision::Wait:
          break;
        case ClockSchedule::Decision::SkipBusy:
          channel.collector().record(ExternalCounter::SampleSkippedBusy);
          break;
        case ClockSchedule::Decision::Submit:
          submit(channel, now);
          break;
        }
      }
    }
  } catch (...) {
    check(cudaThreadExchangeStreamCaptureMode(&mode), source_.producer, "restore sampling capture mode");
    throw;
  }
  check(cudaThreadExchangeStreamCaptureMode(&mode), source_.producer, "restore sampling capture mode");
  return aborting || (closing && (stopped_ || Clock::now() >= close_deadline || (final_attempt_ && reported_)));
}

} // namespace xpool::devkit::timeline
