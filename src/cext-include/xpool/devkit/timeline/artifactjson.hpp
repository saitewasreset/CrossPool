#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include <xpool/devkit/timeline/attachments.hpp>
#include <xpool/devkit/timeline/batch.hpp>
#include <xpool/devkit/timeline/contract.hpp>
#include <xpool/devkit/timeline/error.hpp>
#include <xpool/devkit/timeline/identity.hpp>
#include <xpool/devkit/timeline/writer.hpp>

namespace xpool::devkit::timeline::detail {

inline std::string identity_string(const IdentityUuid &identity) {
  const auto encoded = format_identity_uuid(identity);
  return {encoded.data(), encoded.size()};
}

inline nlohmann::ordered_json source_json(const BatchSource &source) {
  return {{"contract_version", kContractVersion},
          {"run_id", identity_string(source.run_id)},
          {"producer_id", source.producer}};
}

inline std::string dump_artifact(const nlohmann::ordered_json &document, std::uint64_t producer, std::string_view kind,
                                 CollectionErrorCode code) {
  try {
    return document.dump() + '\n';
  } catch (const nlohmann::ordered_json::exception &cause) {
    throw CollectionError(code, producer, "xpool " + std::string{kind} + " JSON serialization failed", std::nullopt,
                          cause.what());
  }
}

// Publish the closing index for a payload whose publication outcome is known.
void publish_routing_index(RawWriter &writer, const BatchSource &source, std::span<const RoutingAttachment> records,
                           std::optional<std::string_view> published_path);

} // namespace xpool::devkit::timeline::detail
