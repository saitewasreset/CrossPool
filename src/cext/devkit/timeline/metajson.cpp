#include <cstring>

#include <xpool/devkit/timeline/artifactjson.hpp>
#include <xpool/devkit/timeline/metastate.hpp>

namespace xpool::devkit::timeline::detail {
namespace {

using Json = nlohmann::ordered_json;

Json process(const ProcessIdentity &value) {
  return {{"creation_id", identity_string(value.creation_id)},
          {"pid", value.pid},
          {"runtime_role", xpool::name(value.runtime_role)}};
}

std::string_view capability(MetadataCapability value) {
  switch (value) {
  case MetadataCapability::Enabled:
    return "enabled";
  case MetadataCapability::Disabled:
    return "disabled";
  case MetadataCapability::NotApplicable:
    return "not_applicable";
  case MetadataCapability::Unavailable:
    return "unavailable";
  }
  return {};
}
std::string_view artifact_status(MetadataArtifactStatus value) {
  switch (value) {
  case MetadataArtifactStatus::Published:
    return "published";
  case MetadataArtifactStatus::Unavailable:
    return "unavailable";
  case MetadataArtifactStatus::Missing:
    return "missing";
  case MetadataArtifactStatus::PublishFailed:
    return "publish_failed";
  }
  return {};
}
Json configuration(const CollectionPolicy &policy) {
  const auto &limits = policy.limits;
  const auto &observers = policy.observers;
  return {{"timeline", policy.unified},
          {"device_bytes", limits.device_bytes},
          {"host_bytes", limits.host_bytes},
          {"chunk_bytes", limits.chunk_bytes},
          {"collection_interval_ms", limits.collection_interval_ms},
          {"disk_bytes", limits.disk_bytes},
          {"metadata_reserve_bytes", limits.metadata_reserve_bytes},
          {"shutdown_wait_ms", limits.shutdown_wait_ms},
          {"calibration_block_attempts", limits.calibration_block_attempts},
          {"device_event_slot_capacity", limits.device_event_slot_capacity},
          {"endpoint_capacity", limits.endpoint_capacity},
          {"context_slot_capacity", limits.context_slot_capacity},
          {"sampler_slot_capacity", limits.sampler_slot_capacity},
          {"transport_observer", {{"enable", observers.transport_observer.enable}}},
          {"fabric_observer", {{"enable", observers.fabric_observer.enable}}},
          {"graph_observer", {{"enable", observers.graph_observer.enable}}},
          {"ffn_routing_observer",
           {{"enable", observers.ffn_routing_observer.enable},
            {"record_capacity", observers.ffn_routing_observer.record_capacity}}},
          {"explicit_transport_identity_consumer", policy.explicit_transport_identity_consumer}};
}

} // namespace

std::span<const std::byte> MetadataState::render(std::uint64_t revision) {
  if (revision == 0)
    invalid("xpool metadata revision must be positive");
  validate();
  rendered_revision = 0;
  document_size = 0;

  // Start with the source identity and the registered producer inventory.
  auto out = source_json(source);
  out["revision"] = revision;
  out["process"] = process(producer(source.producer)->process.process);
  out["clock_domain_id"] = source.clock_domain_id;
  auto producer_entries = Json::array();
  for (const auto &entry : producers) {
    producer_entries.push_back({{"id", entry.source.producer},
                                {"source", entry.device ? "device" : "host"},
                                {"process", process(entry.process.process)},
                                {"process_creation_id", identity_string(entry.process.process.creation_id)},
                                {"clock_domain_id", entry.source.clock_domain_id}});
  }
  out["producers"] = std::move(producer_entries);

  // Project the generation layouts and the host/device clock facts.
  auto generation_entries = Json::array();
  for (const auto &entry : generations) {
    auto topologies = Json::array();
    auto models = Json::array();
    for (const auto &model : entry.models) {
      auto topology = Json{{"atn_tp_size", model.tp}, {"atn_dp_size", model.dp}};
      if (model.ffn_tp)
        topology["ffn_tp_size"] = *model.ffn_tp;
      topologies.push_back(std::move(topology));
      models.push_back({{"instance_index", model.instance_index}, {"model_id", model.model_id}});
    }
    auto members = Json::array();
    for (const auto &member : entry.pe_members) {
      members.push_back({{"pe", static_cast<std::uint64_t>(member.pe)},
                         {"host_producer", member.host_producer},
                         {"device_producer", member.device_producer}});
    }
    generation_entries.push_back({{"id", entry.id},
                                  {"fabric_generation", entry.production},
                                  {"atnagent_count", entry.atn_count},
                                  {"ffnagent_count", entry.ffn_count},
                                  {"model_topologies", std::move(topologies)},
                                  {"pe_members", std::move(members)},
                                  {"scheduler", entry.fifo ? "fifo" : "random"},
                                  {"models", std::move(models)}});
  }
  out["generations"] = std::move(generation_entries);
  auto clock_entries = Json::array();
  for (const auto &entry : clocks) {
    auto clock =
        Json{{"id", entry.id}, {"kind", entry.device ? "device_globaltimer" : "host_monotonic"}, {"unit", "ns"}};
    if (entry.device) {
      clock["process_creation_id"] = identity_string(entry.owner);
      clock["physical_device_uuid"] = entry.physical;
      clock["logical_device"] = entry.logical_device;
      clock["raw_epoch"] = entry.epoch;
    } else {
      clock["host_creation_id"] = identity_string(entry.owner);
    }
    clock_entries.push_back(std::move(clock));
  }
  out["clock_domains"] = std::move(clock_entries);

  // Publish only the endpoint, template, and attachment fields in the contract.
  auto endpoint_entries = Json::array();
  for (const auto &entry : endpoints) {
    auto endpoint = Json{{"owner_producer", entry.owner},
                         {"endpoint_sequence", entry.sequence},
                         {"generation", entry.generation},
                         {"instance_index", entry.instance_index},
                         {"instance_rank", entry.rank},
                         {"model_id", entry.model_id},
                         {"sites", Json::array({{{"producer", entry.instance_producer}, {"site", "instance"}},
                                                {{"producer", entry.owner}, {"site", "atnagent"}}})}};
    if (entry.supersedes)
      endpoint["supersedes_endpoint_sequence"] = *entry.supersedes;
    endpoint_entries.push_back(std::move(endpoint));
  }
  out["endpoints"] = std::move(endpoint_entries);
  auto template_entries = Json::array();
  for (const auto &entry : templates) {
    auto graph_template =
        Json{{"owner_producer", entry.owner}, {"template_sequence", entry.sequence}, {"kind", entry.kind}};
    if (entry.has_backend)
      graph_template["backend_class"] = entry.backend;
    if (entry.signature)
      graph_template["signature_index"] = *entry.signature;
    if (entry.lane)
      graph_template["lane_index"] = *entry.lane;
    graph_template["compute_templates"] = entry.compute;
    template_entries.push_back(std::move(graph_template));
  }
  out["graph_templates"] = std::move(template_entries);
  auto artifact_entries = Json::array();
  for (const auto &entry : artifacts) {
    artifact_entries.push_back({{"id", entry.id},
                                {"kind", entry.kind},
                                {"status", artifact_status(entry.status)},
                                {"path", entry.has_path ? Json(entry.path) : Json(nullptr)}});
  }
  out["artifacts"] = std::move(artifact_entries);
  out["capabilities"] = {{"transport", capability(capabilities.transport)},
                         {"fabric", capability(capabilities.fabric)},
                         {"graph", capability(capabilities.graph)},
                         {"routing", capability(capabilities.routing)},
                         {"calibration", capability(capabilities.calibration)}};
  out["configuration"] = configuration(policy);

  // Commit the preview only after the complete document fits its admitted buffer.
  const auto bytes = dump_artifact(out, source.producer, "metadata", CollectionErrorCode::MetadataUnavailable);
  capacity(bytes.size() <= limits.document_bytes);
  std::memcpy(document, bytes.data(), bytes.size());
  document_size = bytes.size();
  rendered_revision = revision;
  return {document, document_size};
}

} // namespace xpool::devkit::timeline::detail
