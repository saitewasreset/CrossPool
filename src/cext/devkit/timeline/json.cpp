#include <xpool/devkit/timeline/json.hpp>

#include <algorithm>
#include <cassert>
#include <charconv>
#include <limits>
#include <stdexcept>

#include <xpool/devkit/timeline/contract.hpp>
#include <xpool/devkit/timeline/error.hpp>
#include <xpool/devkit/timeline/identity.hpp>

namespace xpool::devkit::timeline::detail {

void JsonOutput::begin_source_document(const BatchSource &source) {
  first_field("contract_version", kContractVersion);
  field("run_id", source.run_id);
  field("producer_id", source.producer);
}

void JsonOutput::value(const IdentityUuid &value) {
  const auto encoded = format_identity_uuid(value);
  text("\"");
  text({encoded.data(), encoded.size()});
  text("\"");
}

void JsonOutput::value(const std::array<std::byte, 32> &value) {
  constexpr auto digits = std::string_view{"0123456789abcdef"};
  std::array<char, 66> encoded;
  encoded.front() = encoded.back() = '"';
  for (std::size_t i = 0; i < value.size(); ++i) {
    const auto byte = std::to_integer<unsigned>(value[i]);
    encoded[1 + 2 * i] = digits[byte >> 4];
    encoded[2 + 2 * i] = digits[byte & 15];
  }
  text({encoded.data(), encoded.size()});
}

void JsonOutput::flush() {
  if (used_ > std::numeric_limits<std::size_t>::max() - total_)
    throw std::length_error("xpool snapshot JSON size overflows");
  if (used_ != 0 && sink_->write)
    sink_->write(sink_->context, {storage_, used_});
  total_ += used_;
  used_ = 0;
}

void JsonOutput::text(std::string_view value) {
  if (!sink_ && value.size() > sizeof(storage_) - used_)
    throw CollectionError(CollectionErrorCode::ResourceBudget, 0, "xpool quality formatting capacity exceeded");
  while (!value.empty()) {
    const auto count = std::min(value.size(), sizeof(storage_) - used_);
    std::copy_n(value.data(), count, storage_ + used_);
    used_ += count;
    value.remove_prefix(count);
    if (used_ == sizeof(storage_) && sink_)
      flush();
  }
}

void JsonOutput::number(std::uint64_t value) {
  char storage[20];
  const auto result = std::to_chars(storage, storage + sizeof(storage), value);
  text({storage, static_cast<std::size_t>(result.ptr - storage)});
}

void JsonOutput::quoted(std::string_view value) {
  constexpr auto hex = std::string_view{"0123456789abcdef"};
  text("\"");
  std::size_t start = 0;
  for (std::size_t i = 0; i < value.size(); ++i) {
    const auto character = value[i];
    const auto byte = static_cast<unsigned char>(character);
    if (character != '"' && character != '\\' && byte >= 32)
      continue;
    text(value.substr(start, i - start));
    start = i + 1;
    if (character == '"' || character == '\\') {
      const char escaped[] = {'\\', character};
      text({escaped, sizeof(escaped)});
    } else {
      const char escaped[] = {'\\', 'u', '0', '0', hex[byte >> 4], hex[byte & 15]};
      text({escaped, sizeof(escaped)});
    }
  }
  text(value.substr(start));
  text("\"");
}

std::span<const std::byte> JsonOutput::fixed_bytes() const {
  assert(!sink_);
  return std::as_bytes(std::span{storage_}.first(used_));
}

std::size_t JsonOutput::finish() {
  if (!sink_)
    return used_;
  flush();
  return total_;
}

} // namespace xpool::devkit::timeline::detail
