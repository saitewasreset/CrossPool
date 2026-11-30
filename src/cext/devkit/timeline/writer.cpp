#include <xpool/devkit/timeline/writer.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstring>
#include <limits>
#include <string_view>

#include <fcntl.h>
#include <linux/fs.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <xpool/devkit/timeline/digest.hpp>
#include <xpool/devkit/timeline/identity.hpp>
#include <xpool/devkit/timeline/json.hpp>

namespace xpool::devkit::timeline {

namespace {

[[noreturn]] void io_error(std::uint64_t producer, const char *path, int cause) {
  throw CollectionError(CollectionErrorCode::Io, producer, "xpool raw artifact publication failed", path,
                        std::strerror(cause));
}

} // namespace

std::filesystem::path run_directory(std::string_view outdir, const BatchSource &source) {
  const auto run = format_identity_uuid(source.run_id);
  return std::filesystem::path{outdir} / ("timeline." + std::string{run.data(), run.size()});
}

RawWriter::RawWriter(BatchSource source, std::filesystem::path outdir, MemoryBudget &host, DiskBudget &disk,
                     std::size_t chunk_bytes, std::size_t metadata_capacity)
    : source_(source), host_(host), disk_(disk), chunk_bytes_(chunk_bytes), metadata_capacity_(metadata_capacity),
      path_resource_(host, MemoryKind::Writer, source.producer), directories_(&path_resource_),
      final_path_(&path_resource_), temporary_path_(&path_resource_),
      registry_resource_(host, MemoryKind::Metadata, source.producer), metadata_(&registry_resource_) {
  if (source.producer == 0 || source.clock_domain_id == 0 || outdir.empty() || !outdir.is_absolute() ||
      outdir.native().size() > 4096 || chunk_bytes < Chunk::required_bytes(1) || chunk_bytes > Chunk::maximum_bytes ||
      metadata_capacity == 0) {
    throw CollectionError(CollectionErrorCode::ResourceBudget, source.producer, "xpool raw Writer sizing is invalid");
  }
  directories_.reserve(4);
  directories_.emplace_back(outdir.lexically_normal().native());
  final_path_.reserve(directories_.front().size() + 128);
  temporary_path_.reserve(directories_.front().size() + 132);
  metadata_.reserve(metadata_capacity_);
  scratch_ = static_cast<std::byte *>(
      host_.allocate_storage(chunk_bytes_, alignof(std::max_align_t), MemoryKind::Writer, source_.producer));
}

RawWriter::~RawWriter() {
  host_.deallocate_storage(scratch_, chunk_bytes_, alignof(std::max_align_t), MemoryKind::Writer);
}

void RawWriter::register_directory(EvidenceClass kind, const std::filesystem::path &outdir) {
  const auto lock = std::lock_guard{directory_mutex_};
  const auto index = static_cast<std::size_t>(kind);
  if (index >= class_directories_.size() || outdir.empty() || !outdir.is_absolute() || outdir.native().size() > 4096 ||
      outdir.native().find('\0') != std::string::npos)
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, source_.producer, "invalid evidence directory");
  const auto normalized = outdir.lexically_normal().native();
  if (class_registered_[index] && std::string_view{directories_[class_directories_[index]]} != normalized)
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, source_.producer, "evidence directory changed");
  auto position = std::size_t{0};
  while (position < directories_.size() && std::string_view{directories_[position]} != normalized)
    ++position;
  if (position == directories_.size()) {
    if (position == class_directories_.size())
      throw CollectionError(CollectionErrorCode::ResourceBudget, source_.producer, "evidence directory registry full");
    final_path_.reserve(normalized.size() + 128);
    temporary_path_.reserve(normalized.size() + 132);
    directories_.emplace_back(normalized);
  }
  class_directories_[index] = position;
  class_registered_[index] = true;
}

std::size_t RawWriter::event_directory(const Event &event) const {
  const auto kind = event.kind < 200   ? EvidenceClass::Transport
                    : event.kind < 500 ? EvidenceClass::Fabric
                    : event.kind < 550 ? EvidenceClass::Graph
                                       : EvidenceClass::Routing;
  return class_directories_[static_cast<std::size_t>(kind)];
}

void RawWriter::begin_path(std::string_view prefix, std::size_t directory) {
  final_path_ = directories_[directory];
  final_path_ += '/';
  final_path_ += prefix;
}
void RawWriter::append_number(std::uint64_t value) {
  auto digits = std::array<char, 20>{};
  const auto converted = std::to_chars(digits.data(), digits.data() + digits.size(), value);
  final_path_.append(digits.data(), converted.ptr);
}
void RawWriter::publish_file(std::span<const std::byte> bytes, DiskKind kind) {
  auto admission = disk_.reserve(bytes.size(), kind, source_.producer);
  temporary_path_ = final_path_;
  temporary_path_ += ".tmp";
  // All path buffers were admitted before service. Directory preparation runs
  // here on the Writer, using that same fixed buffer and no filesystem owner.
  for (auto offset = std::size_t{1}; offset < final_path_.size(); ++offset) {
    if (final_path_[offset] != '/')
      continue;
    final_path_[offset] = '\0';
    const auto result = ::mkdir(final_path_.c_str(), 0700);
    const auto cause = errno;
    final_path_[offset] = '/';
    if (result != 0 && cause != EEXIST)
      io_error(source_.producer, temporary_path_.c_str(), cause);
  }
  auto descriptor = ::open(temporary_path_.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  if (descriptor < 0) {
    io_error(source_.producer, temporary_path_.c_str(), errno);
  }
  auto written = std::size_t{0};
  auto failure = 0;
  while (written < bytes.size()) {
    const auto count = ::write(descriptor, bytes.data() + written, bytes.size() - written);
    if (count < 0 && errno == EINTR) {
      continue;
    }
    if (count <= 0) {
      failure = count == 0 ? EIO : errno;
      break;
    }
    written += static_cast<std::size_t>(count);
  }
  const auto closed = ::close(descriptor);
  if (closed != 0 && failure == 0) {
    failure = errno;
  }
  // The complete file admission becomes its surviving extent on every path.
  // rename only changes this file's name and needs no second data charge.
  admission.retain(written);
  if (failure != 0) {
    io_error(source_.producer, temporary_path_.c_str(), failure);
  }
  if (::syscall(SYS_renameat2, AT_FDCWD, temporary_path_.c_str(), AT_FDCWD, final_path_.c_str(), RENAME_NOREPLACE) !=
      0) {
    io_error(source_.producer, temporary_path_.c_str(), errno);
  }
}

void RawWriter::publish_attachment(std::string_view path, std::span<const std::byte> bytes, bool index,
                                   EvidenceClass kind) {
  const auto lock = std::lock_guard{directory_mutex_};
  if (path.empty() || path.front() == '/' || path.find("..") != path.npos || path.find('\0') != path.npos)
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, source_.producer, "invalid attachment path");
  begin_path(path, class_directories_.at(static_cast<std::size_t>(kind)));
  publish_file(bytes, index ? DiskKind::Metadata : DiskKind::Data);
}

MetadataPublication RawWriter::publish_metadata(std::uint64_t revision, std::span<const std::byte> bytes) {
  const auto lock = std::lock_guard{directory_mutex_};
  if (revision == 0 || (!metadata_.empty() && revision <= metadata_.back().revision) ||
      metadata_.size() == metadata_capacity_ || bytes.empty() || bytes.back() != std::byte{'\n'}) {
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, source_.producer,
                          "xpool metadata needs bounded increasing revisions and a final newline");
  }
  const auto result = MetadataPublication{revision, sha256(bytes)};
  publish_metadata_directories(result, bytes);
  // Capacity is reserved before service and this trivial value cannot throw.
  metadata_.push_back(result);
  return result;
}

void RawWriter::publish_metadata_directories(const MetadataPublication &publication, std::span<const std::byte> bytes) {
  for (auto directory = std::size_t{0}; directory < directories_.size(); ++directory) {
    if (directory_metadata_[directory] >= publication.revision)
      continue;
    begin_path("metadata.", directory);
    append_number(source_.producer);
    final_path_ += '.';
    append_number(publication.revision);
    final_path_ += ".json";
    publish_file(bytes, DiskKind::Metadata);
    directory_metadata_[directory] = publication.revision;
  }
}

void RawWriter::publish(BatchView batch) {
  const auto lock = std::lock_guard{directory_mutex_};
  const auto metadata = std::ranges::find(metadata_, batch.info.metadata_revision, &MetadataPublication::revision);
  if (batch.source != source_ || metadata == metadata_.end() ||
      !std::equal(batch.info.metadata_sha256_prefix.begin(), batch.info.metadata_sha256_prefix.end(),
                  metadata->sha256.begin())) {
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, source_.producer,
                          "xpool chunk requires its exact published source metadata");
  }
  const auto sequence = chunks_.try_next();
  if (sequence == 0) {
    throw CollectionError(CollectionErrorCode::ResourceBudget, source_.producer, "xpool chunk identities exhausted");
  }
  auto encoded = std::span<const std::byte>{};
  try {
    encoded = batch.chunk(sequence).encode({scratch_, chunk_bytes_});
  } catch (const std::exception &cause) {
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, source_.producer,
                          "xpool chunk encoding rejected its input", std::nullopt, cause.what());
  }
  begin_path("chunks/", event_directory(batch.events.front()));
  append_number(source_.producer);
  final_path_ += '/';
  append_number(sequence);
  final_path_ += ".xpool";
  publish_file(encoded, DiskKind::Data);
}

void RawWriter::publish_pending_metadata(const MetadataCatalog &catalog) {
  const auto lock = std::lock_guard{directory_mutex_};
  const auto count = catalog.size();
  if (count != 0)
    ensure_metadata(catalog.at(count - 1)->revision, catalog);
}

void RawWriter::ensure_metadata(std::uint64_t revision, const MetadataCatalog &catalog) {
  if (source_ != catalog.source())
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, source_.producer,
                          "xpool writer metadata catalog belongs to another source");
  for (auto index = std::size_t{0}; index < catalog.size(); ++index) {
    const auto document = *catalog.at(index);
    if (document.revision > revision)
      break;
    const auto published = std::ranges::find(metadata_, document.revision, &MetadataPublication::revision);
    if (published == metadata_.end())
      publish_metadata(document.revision, document.bytes);
    else if (published->sha256 != document.sha256)
      throw CollectionError(CollectionErrorCode::MetadataUnavailable, source_.producer,
                            "xpool immutable metadata revision has different bytes");
    else
      publish_metadata_directories(*published, document.bytes);
    if (document.revision == revision)
      return;
  }
  throw CollectionError(CollectionErrorCode::MetadataUnavailable, source_.producer,
                        "xpool writer cannot publish the batch's frozen metadata revision");
}

bool RawWriter::write_one(Collector &collector, const MetadataCatalog *catalog) {
  const auto lock = std::lock_guard{directory_mutex_};
  if (collector.source() != source_) {
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, source_.producer,
                          "xpool Writer and Collector registrations differ");
  }
  if (chunks_.quiescent_value() == std::numeric_limits<std::uint64_t>::max()) {
    collector.fail(StopReason::IdentityExhausted);
  }
  if (collector.stop_requested()) {
    collector.discard_ready();
    return false;
  }
  const auto maximum = static_cast<std::uint32_t>((chunk_bytes_ - Chunk::header_bytes) / Event::encoded_bytes);
  const auto result = poll(collector, maximum);
  if (!result.token) {
    return false;
  }
  auto metadata_stage = catalog != nullptr;
  auto exported = std::uint64_t{0};
  try {
    auto batch = collector.view(*result.token);
    if (catalog)
      ensure_metadata(batch.info.metadata_revision, *catalog);
    metadata_stage = false;
    // Split without copying payloads; every successful prefix keeps its real
    // publication outcome even if a subsequent directory fails.
    while (!batch.events.empty()) {
      const auto directory = event_directory(batch.events.front());
      auto count = std::size_t{1};
      while (count < batch.events.size() && event_directory(batch.events[count]) == directory)
        ++count;
      publish({batch.source, batch.info, batch.events.first(count)});
      exported += count;
      batch.events = batch.events.subspan(count);
    }
  } catch (const CollectionError &cause) {
    const auto reason = cause.code() == CollectionErrorCode::ResourceBudget
                            ? StopReason::DiskQuota
                            : (metadata_stage || cause.code() == CollectionErrorCode::MetadataUnavailable
                                   ? StopReason::MetadataUnavailable
                                   : StopReason::IoError);
    collector.fail(reason);
    collector.report(*result.token, {.exported = exported, .post_commit_lost = result.events.size() - exported});
    release(collector, *result.token);
    throw;
  } catch (const std::exception &cause) {
    collector.fail(StopReason::MetadataUnavailable);
    collector.report(*result.token, {.exported = exported, .post_commit_lost = result.events.size() - exported});
    release(collector, *result.token);
    throw CollectionError(CollectionErrorCode::Allocation, source_.producer,
                          "xpool Writer failed before complete publication", std::nullopt, cause.what());
  }
  collector.report(*result.token, {.exported = result.events.size()});
  release(collector, *result.token);
  return true;
}

void RawWriter::publish_quality(const QualitySnapshot &snapshot) {
  const auto lock = std::lock_guard{directory_mutex_};
  if (snapshot.contract_version != kContractVersion || snapshot.run_id != source_.run_id ||
      snapshot.producer_id != source_.producer || snapshot.revision == 0 || snapshot.revision <= quality_revision_) {
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, source_.producer,
                          "xpool quality publication needs matching increasing identities");
  }
  detail::JsonOutput output;
  output.begin_source_document(source_);
  output.field("revision", snapshot.revision);
  output.field("host_time_ns", snapshot.host_time_ns);
  constexpr auto collection_names = std::array{"active", "stopped", "closed"};
  constexpr auto export_names = std::array{"active", "failed", "closed"};
  constexpr auto stop_names =
      std::array{"disk_quota", "io_error", "metadata_unavailable", "identity_exhausted", "shutdown_deadline"};
  constexpr auto tail_names = std::array{"complete", "pending", "unknown"};
  output.field("collection_state", collection_names.at(static_cast<std::size_t>(snapshot.collection_state)));
  output.field("export_state", export_names.at(static_cast<std::size_t>(snapshot.export_state)));
  const auto reason =
      snapshot.stop_reason
          ? std::optional<std::string_view>{stop_names.at(static_cast<std::size_t>(*snapshot.stop_reason))}
          : std::nullopt;
  output.field("stop_reason", reason);
  output.field("last_attempted_sequence", snapshot.last_attempted_sequence);
  output.text(",\"counters\":");
  output.first_field("attempted", snapshot.counters.attempted);
  output.field("committed", snapshot.counters.committed);
  output.field("dropped_full", snapshot.counters.dropped_full);
  output.field("abandoned", snapshot.counters.abandoned);
  output.field("stale_token", snapshot.counters.stale_token);
  output.field("duplicate_commit", snapshot.counters.duplicate_commit);
  output.field("copied", snapshot.counters.copied);
  output.field("exported", snapshot.counters.exported);
  output.field("post_commit_lost", snapshot.counters.post_commit_lost);
  output.field("attachment_attempted", snapshot.counters.attachment_attempted);
  output.field("attachment_capacity_exhausted", snapshot.counters.attachment_capacity_exhausted);
  output.field("attachment_payload_oversize", snapshot.counters.attachment_payload_oversize);
  output.field("attachment_not_collected", snapshot.counters.attachment_not_collected);
  output.field("attachment_publish_failed", snapshot.counters.attachment_publish_failed);
  output.field("sample_attempted", snapshot.counters.sample_attempted);
  output.field("sample_failed", snapshot.counters.sample_failed);
  output.field("sample_skipped_busy", snapshot.counters.sample_skipped_busy);
  output.field("context_unavailable", snapshot.counters.context_unavailable);
  output.text("}");
  output.field("pending", snapshot.pending);
  output.field("tail", tail_names.at(static_cast<std::size_t>(snapshot.tail)));
  output.field("counter_exhausted", snapshot.counter_exhausted);
  output.field("exact_totals", snapshot.exact_totals);
  output.text("}\n");
  for (auto directory = std::size_t{0}; directory < directories_.size(); ++directory) {
    begin_path("quality.", directory);
    append_number(source_.producer);
    final_path_ += '.';
    append_number(snapshot.revision);
    final_path_ += ".json";
    publish_file(output.fixed_bytes(), DiskKind::Metadata);
  }
  quality_revision_ = snapshot.revision;
}

} // namespace xpool::devkit::timeline
