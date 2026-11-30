#pragma once

/// \file xpool/devkit/timeline/json.hpp
/// \brief Bounded native JSON output for timeline evidence.

#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace xpool::devkit::timeline {

struct BatchSource;

/// Synchronous borrowed destination. Each callback consumes its bytes before
/// returning; views expire on return. Exceptions propagate to the file owner,
/// which retains and charges any partial temporary file. A null callback counts
/// exact output bytes without retaining them, for disk admission before create.
struct JsonSink {
  /// Destination owner, alive through serialization.
  void *context = nullptr;
  /// Optional synchronous write operation; may throw on an incomplete write.
  void (*write)(void *, std::string_view) = nullptr;
};

namespace detail {

/// \cond INTERNAL
// A small stack buffer is part of the declared Writer worker stack. It does
// not grow with the document.
class JsonOutput {
public:
  // Without a sink the complete document must fit the worker's fixed buffer.
  JsonOutput() = default;
  explicit JsonOutput(JsonSink sink) : sink_(sink) {}
  // Open an artifact object with its C0 version, Run and Producer fields.
  void begin_source_document(const BatchSource &source);
  // Schema keys are trusted, unescaped names. Values use their actual JSON type.
  void first_field(std::string_view name, const auto &v) {
    text("{\"");
    member(name, v);
  }
  void field(std::string_view name, const auto &v) {
    text(",\"");
    member(name, v);
  }
  // Emit comma-separated items in source order, including an empty range.
  void items(const auto &range, auto emit) {
    bool first = true;
    for (const auto &item : range) {
      if (!first)
        text(",");
      first = false;
      emit(item);
    }
  }
  void text(std::string_view value);
  void number(std::uint64_t value);
  void quoted(std::string_view value);
  // For a sinkless document only. The borrowed view expires at the next write.
  std::span<const std::byte> fixed_bytes() const;
  std::size_t finish();

private:
  void member(std::string_view name, const auto &v) {
    text(name);
    text("\":");
    value(v);
  }
  template <std::integral T> void value(T n) {
    if constexpr (std::same_as<T, bool>)
      text(n ? "true" : "false");
    else
      number(static_cast<std::uint64_t>(n));
  }
  void value(std::string_view s) { quoted(s); }
  void value(const std::array<std::byte, 16> &uuid);
  void value(const std::array<std::byte, 32> &digest);
  template <typename T> void value(const std::optional<T> &v) {
    if (v)
      value(*v);
    else
      text("null");
  }
  void flush();
  const std::optional<JsonSink> sink_;
  char storage_[4096]{};
  std::size_t used_ = 0;
  std::size_t total_ = 0;
};
/// \endcond

} // namespace detail
} // namespace xpool::devkit::timeline
