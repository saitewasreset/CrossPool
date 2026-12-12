#pragma once

/// \file xpool/devkit/timeline/writer.hpp
/// \brief Bounded Native raw-file publication on the dedicated Writer lane.

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory_resource>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <xpool/devkit/timeline/collector.hpp>
#include <xpool/devkit/timeline/disk.hpp>
#include <xpool/devkit/timeline/metadata.hpp>
#include <xpool/devkit/timeline/resource.hpp>

namespace xpool::devkit::timeline {

/// Per-Run publication root beneath an observer's configured output directory.
std::filesystem::path run_directory(std::string_view outdir, const BatchSource &source);

/// Collection directory selected by the actual Event or attachment class.
enum class EvidenceClass : std::size_t {
  Transport,   ///< Transport protocol boundaries and anomalies.
  Fabric,      ///< Fabric protocol boundaries.
  Graph,       ///< Graph activity and installed structures.
  Routing,     ///< Routing publication and tensors.
  Calibration, ///< Paired clock sampling outcomes.
  Count,       ///< Number of registered evidence classes.
};

/// One registered Producer's serial Writer. Run directories are owned by this
/// process; one shared DiskBudget covers every directory and Producer. The
/// caller accounts this control object and bounded filesystem path storage in
/// the process Host budget. The Writer scratch uses that same budget.
/// File I/O runs on the Writer lane, never on a Producer or collection lane.
class RawWriter {
public:
  /// Allocate fixed encoding scratch before service. The source's registered
  /// immutable catalog and both budgets outlive this Writer.
  /// \throws CollectionError for invalid sizing or memory admission/allocation.
  RawWriter(const MetadataCatalog &catalog, std::filesystem::path outdir, MemoryBudget &host, DiskBudget &disk,
            std::size_t chunk_bytes = Chunk::maximum_bytes);
  /// Retire scratch after all serial Writer calls finish.
  ~RawWriter();
  RawWriter(const RawWriter &) = delete;
  RawWriter &operator=(const RawWriter &) = delete;

  /// Register a class directory before that class starts production. Equal
  /// directories share publications. Admission may overlap Writer I/O, never
  /// Collector work. Existing class registrations cannot change directories.
  void register_directory(EvidenceClass kind, const std::filesystem::path &outdir);
  /// Publish all currently registered complete revisions on the Writer lane.
  /// Used at final closure even if the last revision has no referencing chunk.
  /// \throws CollectionError for identity, capacity, quota or file I/O failure.
  void publish_pending_metadata();
  /// Consume at most one prefix, publish, report the actual result and release.
  /// Failure sets the typed stop reason, counts this prefix as lost and
  /// propagates the error to the process Writer. Other queued data is retained
  /// until a later bounded discard. The Collector belongs to the same source.
  /// \throws CollectionError for publication or ownership failures.
  bool write_one(Collector &collector);
  /// Publish one complete immutable timeline quality image from the fixed typed
  /// fields, including nullable pending and cumulative u64 counters.
  /// \throws CollectionError with resource_budget, metadata_unavailable or io.
  void publish_final(std::uint64_t device_clock, std::optional<std::array<std::uint64_t, 3>> rollback);
  void publish_quality(const QualitySnapshot &snapshot);
  /// Publish a Run-relative immutable attachment on the Writer lane.
  void publish_attachment(std::string_view path, std::span<const std::byte> bytes, bool index = false,
                          EvidenceClass kind = EvidenceClass::Routing);
  /// Fixed chunk capacity, including its header.
  std::size_t chunk_bytes() const noexcept { return chunk_bytes_; }

private:
  MetadataRevision ensure_metadata(std::uint64_t revision);
  void publish(BatchView batch);
  void begin_path(std::string_view prefix, std::size_t directory = 0);
  void publish_metadata_directories(const MetadataRevision &document);
  std::size_t event_directory(const Event &event) const;
  void append_number(std::uint64_t value);
  void publish_file(std::span<const std::byte> bytes, DiskKind kind);
  const MetadataCatalog &catalog_;
  const BatchSource &source_;
  MemoryBudget &host_;
  DiskBudget &disk_;
  const std::size_t chunk_bytes_;
  BudgetMemoryResource path_resource_;
  std::mutex directory_mutex_;
  std::pmr::vector<std::pmr::string> directories_;
  static constexpr auto class_count = static_cast<std::size_t>(EvidenceClass::Count);
  std::array<std::size_t, class_count> class_directories_{};
  std::array<bool, class_count> class_registered_{};
  std::array<std::uint64_t, class_count> directory_metadata_{};
  std::pmr::string final_path_;
  std::pmr::string temporary_path_;
  std::byte *scratch_ = nullptr;
  AttemptSequence chunks_{};
  std::uint64_t published_chunks_ = 0;
  std::uint64_t published_metadata_ = 0;
  std::uint64_t published_quality_ = 0;
  std::uint64_t quality_revision_ = 0;
};

} // namespace xpool::devkit::timeline
