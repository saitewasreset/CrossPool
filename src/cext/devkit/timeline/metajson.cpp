#include <cstring>

#include <xpool/devkit/timeline/metastate.hpp>

namespace xpool::devkit::timeline::detail {
namespace {

void process(JsonOutput &out, const ProcessIdentity &value) {
  out.first_field("creation_id", value.creation_id);
  out.field("pid", value.pid);
  out.field("runtime_role", xpool::name(value.runtime_role));
  out.text("}");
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
void configuration(JsonOutput &out, const CollectionPolicy &policy) {
  out.first_field("timeline", policy.unified);
  const auto &limits = policy.limits;
  out.field("device_bytes", limits.device_bytes);
  out.field("host_bytes", limits.host_bytes);
  out.field("chunk_bytes", limits.chunk_bytes);
  out.field("collection_interval_ms", limits.collection_interval_ms);
  out.field("disk_bytes", limits.disk_bytes);
  out.field("metadata_reserve_bytes", limits.metadata_reserve_bytes);
  out.field("shutdown_wait_ms", limits.shutdown_wait_ms);
  out.field("calibration_block_attempts", limits.calibration_block_attempts);
  out.field("device_event_slot_capacity", limits.device_event_slot_capacity);
  out.field("endpoint_capacity", limits.endpoint_capacity);
  out.field("context_slot_capacity", limits.context_slot_capacity);
  out.field("sampler_slot_capacity", limits.sampler_slot_capacity);
  const auto observer = [&](std::string_view prefix, bool enabled) {
    out.text(prefix);
    out.first_field("enable", enabled);
    out.text("}");
  };
  observer(",\"transport_observer\":", policy.observers.transport_observer.enable);
  observer(",\"fabric_observer\":", policy.observers.fabric_observer.enable);
  observer(",\"graph_observer\":", policy.observers.graph_observer.enable);
  out.text(",\"ffn_routing_observer\":");
  out.first_field("enable", policy.observers.ffn_routing_observer.enable);
  out.field("record_capacity", policy.observers.ffn_routing_observer.record_capacity);
  out.text("}");
  out.field("explicit_transport_identity_consumer", policy.explicit_transport_identity_consumer);
  out.field("debug_configuration_sha256", policy.configuration_fingerprint);
  out.field("unified_outdir_sha256", policy.unified_outdir_fingerprint);
  out.text("}");
}

} // namespace

std::span<const std::byte> MetadataState::render(std::uint64_t revision) {
  if (revision == 0)
    invalid("xpool metadata revision must be positive");
  validate();
  rendered_revision = 0;
  document_size = 0;
  auto out = JsonOutput{{this, [](void *context, std::string_view bytes) {
                           auto &state = *static_cast<MetadataState *>(context);
                           state.capacity(bytes.size() <= state.limits.document_bytes - state.document_size);
                           std::memcpy(state.document + state.document_size, bytes.data(), bytes.size());
                           state.document_size += bytes.size();
                         }}};
  const auto *own = producer(source.producer);
  out.begin_source_document(source);
  out.field("revision", revision);
  out.text(",\"process\":");
  process(out, own->process.process);
  out.field("clock_domain_id", source.clock_domain_id);
  out.text(",\"producers\":[");
  out.items(producers, [&](const auto &entry) {
    out.first_field("id", entry.source.producer);
    out.field("source", entry.device ? "device" : "host");
    out.text(",\"process\":");
    process(out, entry.process.process);
    out.field("process_creation_id", entry.process.process.creation_id);
    out.field("clock_domain_id", entry.source.clock_domain_id);
    out.text("}");
  });
  out.text("],\"generations\":[");
  out.items(generations, [&](const auto &entry) {
    out.first_field("id", entry.id);
    out.field("fabric_generation", entry.production);
    out.field("atnagent_count", entry.atn_count);
    out.field("ffnagent_count", entry.ffn_count);
    out.text(",\"model_topologies\":[");
    out.items(entry.models, [&](const auto &model) {
      out.first_field("atn_tp_size", model.tp);
      out.field("atn_dp_size", model.dp);
      if (model.ffn_tp)
        out.field("ffn_tp_size", *model.ffn_tp);
      out.text("}");
    });
    out.text("],\"pe_members\":[");
    out.items(entry.pe_members, [&](const auto &member) {
      out.first_field("pe", member.pe);
      out.field("host_producer", member.host_producer);
      out.field("device_producer", member.device_producer);
      out.text("}");
    });
    out.text("],\"scheduler\":");
    out.quoted(entry.fifo ? "fifo" : "random");
    out.text(",\"models\":[");
    out.items(entry.models, [&](const auto &model) {
      out.first_field("instance_index", model.instance_index);
      out.field("model_id", model.model_id);
      out.text("}");
    });
    out.text("]}");
  });
  out.text("],\"clock_domains\":[");
  out.items(clocks, [&](const auto &entry) {
    out.first_field("id", entry.id);
    out.field("kind", entry.device ? "device_globaltimer" : "host_monotonic");
    out.text(",\"unit\":\"ns\"");
    if (entry.device) {
      out.field("process_creation_id", entry.owner);
      out.field("physical_device_uuid", entry.physical);
      out.field("logical_device", entry.logical_device);
      out.field("raw_epoch", entry.epoch);
    } else {
      out.field("host_creation_id", entry.owner);
    }
    out.text("}");
  });
  out.text("],\"endpoints\":[");
  out.items(endpoints, [&](const auto &entry) {
    out.first_field("owner_producer", entry.owner);
    out.field("endpoint_sequence", entry.sequence);
    out.field("generation", entry.generation);
    out.field("instance_index", entry.instance_index);
    out.field("instance_rank", entry.rank);
    out.field("model_id", entry.model_id);
    out.text(",\"sites\":[{\"producer\":");
    out.number(entry.instance_producer);
    out.text(",\"site\":\"instance\"},{\"producer\":");
    out.number(entry.owner);
    out.text(",\"site\":\"atnagent\"}]");
    if (entry.supersedes)
      out.field("supersedes_endpoint_sequence", *entry.supersedes);
    out.text("}");
  });
  out.text("],\"graph_templates\":[");
  out.items(templates, [&](const auto &entry) {
    out.first_field("owner_producer", entry.owner);
    out.field("template_sequence", entry.sequence);
    out.field("kind", entry.kind);
    if (entry.has_backend)
      out.field("backend_class", entry.backend);
    if (entry.signature)
      out.field("signature_index", *entry.signature);
    if (entry.lane)
      out.field("lane_index", *entry.lane);
    out.text(",\"compute_templates\":[");
    out.items(entry.compute, [&](const auto child) { out.number(child); });
    out.text("]}");
  });
  out.text("],\"artifacts\":[");
  out.items(artifacts, [&](const auto &entry) {
    out.first_field("id", entry.id);
    out.field("kind", entry.kind);
    out.field("status", artifact_status(entry.status));
    out.field("path", entry.has_path ? std::optional<std::string_view>{entry.path} : std::nullopt);
    out.field("sha256", entry.sha256);
    out.text("}");
  });
  out.text("],\"capabilities\":{\"transport\":");
  out.quoted(capability(capabilities.transport));
  out.field("fabric", capability(capabilities.fabric));
  out.field("graph", capability(capabilities.graph));
  out.field("routing", capability(capabilities.routing));
  out.field("calibration", capability(capabilities.calibration));
  out.text("},\"configuration\":");
  configuration(out, policy);
  out.text("}\n");
  const auto total = out.finish();
  if (total != document_size)
    invalid("xpool metadata serialization size disagrees with its bounded sink");
  rendered_revision = revision;
  return {document, document_size};
}

} // namespace xpool::devkit::timeline::detail
