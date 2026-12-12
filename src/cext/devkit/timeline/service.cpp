#include <xpool/devkit/timeline/service.hpp>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <exception>
#include <limits>

#include <sys/mman.h>
#include <unistd.h>

namespace xpool::devkit::timeline {
namespace {
std::atomic<CollectionService *> active{nullptr};
[[noreturn]] void worker_error(int cause) {
  throw CollectionError(CollectionErrorCode::Allocation, 0, "xpool worker setup failed", std::nullopt,
                        std::strerror(cause));
}
void mark_failure(Collector &collector, CollectionErrorCode code) noexcept {
  if (code == CollectionErrorCode::Transfer)
    collector.fail_transfer();
  else
    collector.fail(code == CollectionErrorCode::Io ? StopReason::IoError : StopReason::MetadataUnavailable);
}
std::chrono::steady_clock::time_point retirement_deadline(std::chrono::steady_clock::time_point production_deadline,
                                                          std::chrono::milliseconds maximum_wait) {
  if (maximum_wait.count() < 0 || maximum_wait.count() > 5000)
    throw CollectionError(CollectionErrorCode::ResourceBudget, 0,
                          "xpool shutdown wait requires zero through five seconds");
  return std::min(production_deadline, std::chrono::steady_clock::now() + maximum_wait);
}
} // namespace

CollectionService::Stack::Stack(MemoryBudget &budget) {
  const auto queried = ::sysconf(_SC_PAGESIZE);
  if (queried <= 0)
    worker_error(EINVAL);
  page = static_cast<std::size_t>(queried);
  bytes = 1048576 + page;
  charge = budget.reserve(MemoryKind::Threads, bytes);
  mapping = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (mapping == MAP_FAILED) {
    mapping = nullptr;
    worker_error(errno);
  }
  if (::mprotect(mapping, page, PROT_NONE) != 0) {
    const auto cause = errno;
    ::munmap(mapping, bytes);
    mapping = nullptr;
    worker_error(cause);
  }
}
CollectionService::Stack::~Stack() {
  if (mapping)
    ::munmap(mapping, bytes);
}
void CollectionService::Stack::configure(pthread_attr_t &attributes) const {
  const auto result = ::pthread_attr_setstack(&attributes, static_cast<std::byte *>(mapping) + page, bytes - page);
  if (result != 0)
    worker_error(result);
}

std::shared_ptr<CollectionService> CollectionService::create(std::shared_ptr<MemoryBudget> host,
                                                             std::shared_ptr<DiskBudget> disk, std::size_t sources,
                                                             std::chrono::milliseconds cadence) {
  if (!host || !disk || sources == 0 || sources > 1024 || cadence.count() <= 0)
    throw CollectionError(CollectionErrorCode::ResourceBudget, 0, "xpool service geometry is invalid");
  auto result = make_budgeted_shared<CollectionService>(host, MemoryKind::Control, 0, ConstructionKey{}, host, disk,
                                                        sources, cadence);
  return result;
}
CollectionService::CollectionService(ConstructionKey, std::shared_ptr<MemoryBudget> host,
                                     std::shared_ptr<DiskBudget> disk, std::size_t sources,
                                     std::chrono::milliseconds cadence)
    : host_(std::move(host)), disk_(std::move(disk)), capacity_(sources), cadence_(cadence),
      registry_(*host_, MemoryKind::Control), entries_(&registry_), launches_{{{this, false}, {this, true}}} {
  entries_.resize(capacity_);
  for (auto &stack : stacks_)
    stack = make_budgeted_shared<Stack>(host_, MemoryKind::Control, 0, *host_);
}
CollectionService::~CollectionService() = default;
void CollectionService::require_preparation() const {
  require_registration();
  if (started_)
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, 0, "xpool service cold preparation has closed");
}
void CollectionService::require_registration() const {
  if (stopping_.load(std::memory_order_acquire) || failed())
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, 0, "xpool service registration has closed");
}
void CollectionService::add_host(std::shared_ptr<HostChannel> channel, std::shared_ptr<MetadataCatalog> metadata,
                                 std::filesystem::path outdir, std::size_t chunk_bytes) {
  if (!channel)
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, 0, "xpool Host registration requires its owner");
  const auto initial = channel->info();
  add({std::move(channel), {}, std::move(metadata), {}}, initial, std::move(outdir), chunk_bytes);
}
void CollectionService::add_clock_sampler(std::shared_ptr<ClockSampler> sampler, const std::filesystem::path &outdir) {
  const auto lock = std::lock_guard{lifecycle_};
  require_preparation();
  for (auto &entry : std::span{entries_}.first(source_count_.load(std::memory_order_acquire))) {
    if (entry.host && entry.collector().source() == sampler->source() && !entry.sampler) {
      entry.writer->register_directory(EvidenceClass::Calibration, outdir);
      entry.sampler = std::move(sampler);
      return;
    }
  }
  throw CollectionError(CollectionErrorCode::MetadataUnavailable, sampler->source().producer,
                        "sampling requires one registered Host Source");
}

void CollectionService::add_device(std::shared_ptr<DeviceChannel> channel, BatchInfo initial,
                                   std::shared_ptr<MetadataCatalog> metadata, std::filesystem::path outdir,
                                   std::size_t chunk_bytes) {
  if (!channel)
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, 0, "xpool Device registration requires its owner");
  add({{}, std::move(channel), std::move(metadata), {}}, initial, std::move(outdir), chunk_bytes);
}
void CollectionService::add(Entry entry, BatchInfo initial, std::filesystem::path outdir, std::size_t chunk_bytes) {
  const auto lock = std::lock_guard{lifecycle_};
  require_registration();
  const auto &source = entry.collector().source();
  if (!entry.metadata || !entry.metadata->has_coverage())
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, source.producer,
                          "xpool service requires typed semantic metadata coverage");
  if (entry.metadata->budget_ != host_ || (entry.host && entry.host->host_ != host_) ||
      (entry.device && entry.device->host_ != host_))
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, source.producer,
                          "xpool every source and metadata owner must share the process Host ledger");
  entry.metadata->require_registration(source, initial);
  const auto count = source_count_.load(std::memory_order_acquire);
  if (count == capacity_)
    throw CollectionError(CollectionErrorCode::ResourceBudget, source.producer, "xpool source registry is full");
  for (const auto &previous : std::span{entries_}.first(count))
    if (previous.collector().source().producer == source.producer ||
        previous.collector().source().run_id != source.run_id)
      throw CollectionError(CollectionErrorCode::MetadataUnavailable, source.producer,
                            "xpool service source identity conflicts with registration");
  if (entry.device && (entry.device->transfer_uncertain_ || entry.device->retired()))
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, source.producer,
                          "xpool Device registration cannot reuse uncertain or retired storage");
  entry.writer = make_budgeted_shared<RawWriter>(host_, MemoryKind::Writer, source.producer, *entry.metadata,
                                                 std::move(outdir), *host_, *disk_, chunk_bytes);
  // A running Graph lane cannot observe a half-initialized Device entry. All
  // writer/read owners above coexist before this late Source allocates CUDA.
  if (started_ && entry.device && !entry.device->initialized_)
    entry.device->activate();
  const auto publication = std::lock_guard{wait_mutex_};
  require_registration();
  entries_[count] = std::move(entry);
  // Writer can observe an exporter only after its complete source exists. No
  // worker consults vector end/capacity while lifecycle registration changes.
  source_count_.store(count + 1, std::memory_order_release);
  condition_.notify_all();
}
std::optional<CollectionService::DeviceSource> CollectionService::device_source(BatchSource source) {
  const auto lock = std::lock_guard{lifecycle_};
  require_registration();
  for (const auto &entry : std::span{entries_}.first(source_count_.load(std::memory_order_acquire))) {
    const auto &registered = entry.collector().source();
    if (registered == source && entry.device)
      return DeviceSource{entry.device, entry.metadata};
    if (registered.run_id != source.run_id || registered.producer == source.producer)
      throw CollectionError(CollectionErrorCode::MetadataUnavailable, source.producer,
                            "xpool shared Device Source identity conflicts with registration");
  }
  return std::nullopt;
}

void CollectionService::register_directory(BatchSource source, EvidenceClass kind,
                                           const std::filesystem::path &outdir) {
  const auto lock = std::lock_guard{lifecycle_};
  require_registration();
  for (const auto &entry : std::span{entries_}.first(source_count_.load(std::memory_order_acquire))) {
    if (entry.collector().source() == source) {
      entry.writer->register_directory(kind, outdir);
      return;
    }
  }
  throw CollectionError(CollectionErrorCode::MetadataUnavailable, source.producer,
                        "evidence directory Source is not registered");
}

void CollectionService::submit_artifact(std::shared_ptr<ArtifactJob> job) {
  const auto lifecycle = std::lock_guard{lifecycle_};
  require_registration();
  if (!job)
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, 0, "attachment requires payload owner");
  auto registered = false;
  for (const auto &entry : std::span{entries_}.first(source_count_.load(std::memory_order_acquire)))
    registered = registered || entry.collector().source() == job->source();
  if (!registered)
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, job->source().producer,
                          "attachment source is unregistered");
  const auto lock = std::lock_guard{artifact_mutex_};
  if (artifact_count_ == artifacts_.size())
    throw CollectionError(CollectionErrorCode::ResourceBudget, job->source().producer, "attachment handoff is full");
  artifacts_[(artifact_head_ + artifact_count_) % artifacts_.size()] = std::move(job);
  ++artifact_count_;
  condition_.notify_all();
}

void CollectionService::start() {
  const auto lock = std::lock_guard{lifecycle_};
  require_registration();
  if (started_)
    return;
  require_preparation();
  for (const auto &entry : std::span{entries_}.first(source_count_.load(std::memory_order_acquire)))
    if (entry.device && (!entry.device->initialized_ || entry.device->transfer_uncertain_ || entry.device->retired()))
      throw CollectionError(CollectionErrorCode::MetadataUnavailable, entry.collector().source().producer,
                            "xpool service start requires activated Device sources");
  {
    const auto publication = std::lock_guard{wait_mutex_};
    require_registration();
    auto *expected = static_cast<CollectionService *>(nullptr);
    if (!active.compare_exchange_strong(expected, this))
      throw CollectionError(CollectionErrorCode::ResourceBudget, 0, "xpool process already has collection workers");
    retained_ = shared_from_this();
    started_ = true;
  }
  // Keep the complete owner alive through both actual thread joins.
  for (const auto index : {1U, 0U}) {
    auto attributes = pthread_attr_t{};
    auto result = ::pthread_attr_init(&attributes);
    if (result == 0) {
      try {
        stacks_[index]->configure(attributes);
        result = ::pthread_create(&workers_[index], &attributes, &run, &launches_[index]);
      } catch (...) {
        ::pthread_attr_destroy(&attributes);
        stop();
        failure(CollectionErrorCode::Allocation, 0, "xpool collection worker failed");
        if (!launched_[0] && !launched_[1]) {
          active.store(nullptr, std::memory_order_release);
          retained_.reset();
        }
        throw;
      }
      ::pthread_attr_destroy(&attributes);
    }
    if (result != 0) {
      stop();
      failure(CollectionErrorCode::Allocation, 0, "xpool collection worker creation failed", std::strerror(result));
      if (!launched_[0] && !launched_[1]) {
        active.store(nullptr, std::memory_order_release);
        retained_.reset();
      }
      worker_error(result);
    }
    launched_[index] = true;
  }
}
void CollectionService::stop() noexcept {
  const auto lock = std::lock_guard{wait_mutex_};
  stop_unlocked();
}
void CollectionService::stop_unlocked() noexcept {
  aborting_.store(true, std::memory_order_release);
  stopping_.store(true, std::memory_order_release);
  for (auto &entry : std::span{entries_}.first(source_count_.load(std::memory_order_acquire))) {
    if (entry.host)
      entry.host->buffer().stop();
    else
      entry.device->stop();
  }
  condition_.notify_all();
}
void CollectionService::failure(const CollectionError &error) noexcept {
  failure(error.code(), error.producer(), error.what_without_backtrace(), error.root_cause());
}
void CollectionService::failure(CollectionErrorCode code, std::uint64_t producer, std::string_view message,
                                std::string_view cause) noexcept {
  if (failure_claimed_.test_and_set(std::memory_order_relaxed))
    return;
  const auto copy = [](auto &destination, std::string_view text) {
    const auto count = std::min(text.size(), destination.size() - 1);
    if (count != 0)
      std::copy_n(text.begin(), count, destination.begin());
    if (text.size() > count)
      std::fill_n(destination.begin() + count - 3, 3, '.');
    destination[count] = '\0';
  };
  failure_producer_ = producer;
  copy(failure_message_, message);
  copy(failure_cause_, cause);
  // One lane owns construction. The release publishes all immutable fields;
  // other lanes never wait for it and readers acquire only the completed code.
  failure_.store(static_cast<std::uint32_t>(code), std::memory_order_release);
}
void CollectionService::rethrow_failure() const {
  const auto code = failure_.load(std::memory_order_acquire);
  if (code != 0)
    throw CollectionError(static_cast<CollectionErrorCode>(code), failure_producer_, failure_message_.data(),
                          std::nullopt, failure_cause_.data());
}
void CollectionService::wait_tick(std::chrono::milliseconds period) {
  auto lock = std::unique_lock{wait_mutex_};
  // Stop publication shares this mutex with entry into the timed wait. A stop
  // that arrives during a copy cannot be lost behind the configured cadence.
  if (stopping_.load(std::memory_order_acquire))
    period = std::min(period, std::chrono::milliseconds{1});
  const auto now = std::chrono::steady_clock::now();
  const auto remaining =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::time_point::max() - now);
  condition_.wait_until(lock, now + std::min(period, remaining));
}
void *CollectionService::run(void *argument) noexcept {
  const auto &launch = *static_cast<Launch *>(argument);
  try {
    if (launch.writer)
      launch.owner->write();
    else
      launch.owner->collect();
  } catch (const CollectionError &error) {
    launch.owner->failure(error);
    launch.owner->worker_failed_.store(true, std::memory_order_release);
    launch.owner->stop();
  } catch (const std::exception &error) {
    launch.owner->failure(CollectionErrorCode::Allocation, 0, "xpool collection worker failed", error.what());
    launch.owner->worker_failed_.store(true, std::memory_order_release);
    launch.owner->stop();
  } catch (...) {
    launch.owner->failure(CollectionErrorCode::Allocation, 0, "xpool collection worker raised an unknown exception");
    launch.owner->worker_failed_.store(true, std::memory_order_release);
    launch.owner->stop();
  }
  return nullptr;
}
void CollectionService::collect() {
  for (;;) {
    const auto retired = producers_retired_.load(std::memory_order_acquire);
    auto complete = retired;
    auto in_flight = false;
    for (auto &entry : std::span{entries_}.first(source_count_.load(std::memory_order_acquire))) {
      auto &collector = entry.collector();
      if (collector.source_closed() && (!entry.device || entry.device->retired())) {
        continue;
      }
      try {
        if (collector.stop_requested()) {
          if (entry.host)
            entry.host->buffer().stop();
          else
            entry.device->stop();
        }
        bool host_done = retired;
        if (entry.sampler) {
          const auto aborted = aborting_.load(std::memory_order_acquire) || collector.stop_requested();
          host_done = entry.sampler->tick(*entry.host, cadence_, retired, aborted,
                                          close_deadline_.load(std::memory_order_acquire)) &&
                      retired && entry.sampler->retire_device();
          if (host_done)
            entry.host->buffer().stop();
        }
        if (entry.device) {
          entry.device->tick(retired, entry.metadata->resolver());
        } else {
          const auto copied =
              collector.collect_host(entry.host->buffer(), entry.host->info(), entry.metadata->resolver());
          if (host_done && copied == 0)
            collector.seal_source(entry.host->buffer().quiescent_counts());
        }
      } catch (const CollectionError &error) {
        failure(error);
        mark_failure(collector, error.code());
      } catch (const std::exception &error) {
        failure(CollectionErrorCode::MetadataUnavailable, collector.source().producer,
                "xpool collection operation failed", error.what());
        collector.fail(StopReason::MetadataUnavailable);
      } catch (...) {
        failure(CollectionErrorCode::MetadataUnavailable, collector.source().producer,
                "xpool collection operation raised an unknown exception");
        collector.fail(StopReason::MetadataUnavailable);
      }
      in_flight =
          in_flight || (entry.device && entry.device->in_flight()) || (entry.sampler && entry.sampler->pending());
      complete = complete && collector.source_closed() && (!entry.device || entry.device->retired());
    }
    if (complete) {
      collection_done_.store(true, std::memory_order_release);
      condition_.notify_all();
      return;
    }
    condition_.notify_all();
    wait_tick(retired || in_flight ? std::chrono::milliseconds{1} : cadence_);
  }
}
void CollectionService::write() {
  auto next_quality = std::chrono::steady_clock::now();
  for (;;) {
    const auto collected = collection_done_.load(std::memory_order_acquire);
    const auto sources = std::span{entries_}.first(source_count_.load(std::memory_order_acquire));
    const auto unified =
        collected && std::ranges::any_of(sources, [](const auto &entry) { return entry.sampler != nullptr; });
    auto complete = collected;
    const auto checkpoint = std::chrono::steady_clock::now() >= next_quality;
    auto job = std::shared_ptr<ArtifactJob>{};
    auto attachments_done = false;
    {
      const auto lock = std::lock_guard{artifact_mutex_};
      if (artifact_count_) {
        job = std::move(artifacts_[artifact_head_]);
        artifact_head_ = (artifact_head_ + 1) % artifacts_.size();
        --artifact_count_;
      }
      attachments_done = artifact_count_ == 0;
      complete = complete && attachments_done;
    }
    if (job) {
      for (auto &entry : std::span{entries_}.first(source_count_.load(std::memory_order_acquire))) {
        if (entry.collector().source() != job->source())
          continue;
        try {
          job->write(*entry.writer);
        } catch (const CollectionError &error) {
          entry.collector().record(ExternalCounter::AttachmentPublishFailed, job->routing_count());
          failure(error);
          // Attachment failures leave accepted Event batches eligible for export.
          if (!job->is_routing()) {
            if (error.code() == CollectionErrorCode::ResourceBudget)
              entry.collector().fail(StopReason::DiskQuota);
            else
              mark_failure(entry.collector(), error.code());
          }
        } catch (const std::exception &error) {
          entry.collector().record(ExternalCounter::AttachmentPublishFailed, job->routing_count());
          failure(CollectionErrorCode::Io, job->source().producer, "attachment serialization failed", error.what());
          if (!job->is_routing())
            entry.collector().fail(StopReason::IoError);
        }
      }
    }
    for (auto &entry : std::span{entries_}.first(source_count_.load(std::memory_order_acquire))) {
      if (entry.finished)
        continue;
      auto &collector = entry.collector();
      try {
        const auto wrote = entry.writer->write_one(collector);
        if (collected && !wrote && attachments_done) {
          if (!collector.stop_requested())
            entry.writer->publish_pending_metadata();
          collector.finish_export();
        } else {
          complete = false;
        }
        if (checkpoint || (collected && !wrote))
          entry.writer->publish_quality(quality(collector));
        if (collected && !wrote && attachments_done) {
          if (unified) {
            const auto rollback = entry.sampler ? entry.sampler->rollback() : std::nullopt;
            std::optional<std::array<std::uint64_t, 3>> record;
            if (rollback)
              record = {rollback->attempt, rollback->previous, rollback->current};
            entry.writer->publish_final(entry.sampler ? entry.sampler->device_clock() : 0, record);
          }
          entry.finished = true;
        }
      } catch (const CollectionError &error) {
        failure(error);
        // RawWriter already attributes data/quota failures and leased losses.
        if (error.code() == CollectionErrorCode::Transfer) {
          collector.fail_transfer();
        } else if (!collector.stop_requested()) {
          // All Writer storage was admitted before start. Runtime budget
          // failures here are disk admission, including quality/metadata files.
          if (error.code() == CollectionErrorCode::ResourceBudget)
            collector.fail(StopReason::DiskQuota);
          else
            mark_failure(collector, error.code());
        }
        complete = false;
      } catch (const std::exception &error) {
        failure(CollectionErrorCode::MetadataUnavailable, collector.source().producer, "xpool writer operation failed",
                error.what());
        collector.fail(StopReason::MetadataUnavailable);
        complete = false;
      } catch (...) {
        failure(CollectionErrorCode::MetadataUnavailable, collector.source().producer,
                "xpool collection operation raised an unknown exception");
        collector.fail(StopReason::MetadataUnavailable);
        complete = false;
      }
    }
    if (checkpoint)
      next_quality = std::chrono::steady_clock::now() + std::chrono::seconds{1};
    if (complete) {
      condition_.notify_all();
      return;
    }
    wait_tick(cadence_);
  }
}
void CollectionService::begin_retirement(bool producer_retired, ClockSampler::Clock::time_point deadline) {
  const auto publication = std::lock_guard{wait_mutex_};
  if (!producer_retired) {
    stop_unlocked();
    return;
  }
  stopping_.store(true, std::memory_order_release);
  close_deadline_.store(std::min(deadline, close_deadline_.load()), std::memory_order_release);
  for (auto &entry : std::span{entries_}.first(source_count_.load(std::memory_order_acquire))) {
    if (entry.device)
      entry.device->stop();
    else if (!entry.sampler)
      entry.host->buffer().stop();
  }
  producers_retired_.store(true, std::memory_order_release);
  condition_.notify_all();
}

bool CollectionService::retire_sources(std::chrono::steady_clock::time_point production_deadline, bool producer_retired,
                                       std::chrono::milliseconds maximum_wait) {
  const auto keep_alive = shared_from_this();
  const auto deadline = retirement_deadline(production_deadline, maximum_wait);
  auto lock = std::unique_lock{lifecycle_, std::defer_lock};
  if (!lock.try_lock_until(deadline))
    return collection_done_.load(std::memory_order_acquire);
  if (collection_done_.load(std::memory_order_acquire))
    return true;
  begin_retirement(producer_retired, deadline);
  if (!started_)
    return source_count_.load(std::memory_order_acquire) == 0;
  auto waiting = std::unique_lock{wait_mutex_};
  // Collector publication may race entry into this wait. Bound the sleep just
  // as shutdown does; the original deadline is never restarted by a wakeup.
  while (!collection_done_.load(std::memory_order_acquire)) {
    if (std::chrono::steady_clock::now() >= deadline) {
      for (auto &entry : std::span{entries_}.first(source_count_.load(std::memory_order_acquire)))
        entry.collector().fail(StopReason::ShutdownDeadline);
      return false;
    }
    condition_.wait_until(waiting, std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds{1}));
  }
  return true;
}

bool CollectionService::shutdown(std::chrono::steady_clock::time_point production_deadline, bool producer_retired,
                                 std::chrono::milliseconds maximum_wait) {
  const auto keep_alive = shared_from_this();
  const auto deadline = retirement_deadline(production_deadline, maximum_wait);
  auto lock = std::unique_lock{lifecycle_, std::defer_lock};
  if (!lock.try_lock_until(deadline))
    return joined();
  if (joined())
    return true;
  begin_retirement(producer_retired, deadline);
  if (!started_)
    return source_count_.load(std::memory_order_acquire) == 0;
  for (;;) {
    auto complete = true;
    for (auto index = std::size_t{0}; index < workers_.size(); ++index) {
      if (launched_[index] && !reaped_[index]) {
        const auto result = ::pthread_tryjoin_np(workers_[index], nullptr);
        if (result == 0)
          reaped_[index] = true;
        else if (result != EBUSY)
          failure(CollectionErrorCode::Allocation, 0, "xpool collection worker join failed", std::strerror(result));
      }
      complete = complete && (!launched_[index] || reaped_[index]);
    }
    if (complete && collection_done_.load(std::memory_order_acquire) &&
        !worker_failed_.load(std::memory_order_acquire)) {
      joined_.store(true, std::memory_order_release);
      active.store(nullptr, std::memory_order_release);
      retained_.reset();
      return true;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      for (auto &entry : std::span{entries_}.first(source_count_.load(std::memory_order_acquire)))
        entry.collector().fail(StopReason::ShutdownDeadline);
      return false;
    }
    auto waiting = std::unique_lock{wait_mutex_};
    condition_.wait_until(waiting, std::min(deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds{1}));
  }
}

} // namespace xpool::devkit::timeline
