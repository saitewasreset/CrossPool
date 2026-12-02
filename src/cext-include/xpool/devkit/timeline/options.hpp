#pragma once

/// \file xpool/devkit/timeline/options.hpp
/// \brief Timeline preparation policy and fixed logical Device minimum.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>

namespace xpool::devkit::timeline {

/// Native preparation projection of the resolved debug.timeline policy.
/// Validation is schema/known-minimum checking, not proof that all providers or
/// physical allocations are installed. Native code does not resolve env vars.
struct Options {
  /// Request complete unified collection; providers must also be prepared.
  bool enable = false;
  /// Unified artifact root, absent when unified mode is disabled.
  std::optional<std::filesystem::path> outdir = std::nullopt;
  /// Collection byte limit per process/Device, including every active allocation.
  std::size_t device_bytes = 8388608;
  /// Process-wide Host collection byte limit across observers and readers.
  std::size_t host_bytes = 33554432;
  /// Maximum complete chunk size including its 128-byte header.
  std::size_t chunk_bytes = 1048576;
  /// Background collection cadence, in milliseconds.
  std::uint64_t collection_interval_ms = 100;
  /// Process-wide runtime disk byte limit across directories.
  std::size_t disk_bytes = 1073741824;
  /// Protected metadata/close allowance within the disk limit.
  std::size_t metadata_reserve_bytes = 8388608;
  /// Additional observation wait in milliseconds, within the production deadline.
  std::uint64_t shutdown_wait_ms = 5000;
  /// Fixed block length of ten sampling attempts.
  std::size_t calibration_block_attempts = 10;
  /// Immutable Event slots per Device Producer.
  std::size_t device_event_slot_capacity = 16384;
  /// Maximum simultaneously open Operation IPC regions.
  std::size_t endpoint_capacity = 8;
  /// Process-wide dynamic Context slots in the actual Graph owner.
  std::size_t context_slot_capacity = 64;
  /// Raw Device-clock sample slots in this process.
  std::size_t sampler_slot_capacity = 1;

  /// Check pairing, positive widths, timeline format bounds and the known unified minimum.
  /// Outdir is an absolute resolved path supplied by xpool.config.
  /// \throws CollectionError resource_budget; performs no I/O/CUDA/allocation.
  void validate() const;
  /// Fixed full-category logical lower bound before per-allocation rounding,
  /// transfer scratch or other implementation storage. Never full admission.
  /// \throws CollectionError resource_budget on size overflow.
  std::size_t logical_device_minimum() const;
  bool operator==(const Options &) const = default;
};

} // namespace xpool::devkit::timeline
