#include <xpool/devkit/timeline/attachments.hpp>

#include <chrono>
#include <ctime>
#include <exception>
#include <mutex>
#include <string>

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Logging.h>

#include <xpool/devkit/timeline/artifactjson.hpp>
#include <xpool/devkit/timeline/graphcontext.hpp>
#include <xpool/devkit/timeline/preparation.hpp>
#include <xpool/transport/instance.hpp>
#include <xpool/utils/checked.hpp>
#include <xpool/utils/wait.hpp>

namespace xpool::devkit::timeline {
namespace {
struct AttachmentOwner {
  explicit AttachmentOwner(ProcessBudgets value)
      : budgets(std::move(value)), graph_resource(*budgets.host, MemoryKind::Metadata),
        compute_templates(&graph_resource), native_templates(&graph_resource) {}
  ProcessBudgets budgets;
  MemoryBudget::Reservation routing_charge;
  MemoryBudget::Reservation routing_host_charge;
  MemoryBudget::Reservation native_graph_charge;
  BudgetMemoryResource graph_resource;
  std::pmr::map<std::size_t, std::uint64_t> compute_templates;
  std::pmr::vector<std::pair<std::uint64_t, GraphMode>> native_templates;
  std::shared_ptr<CollectionService> service;
  std::shared_ptr<MetadataRegistry> host;
  std::shared_ptr<MetadataRegistry> device;
  std::shared_ptr<HostChannel> host_channel;
  std::shared_ptr<DeviceChannel> device_channel;
  std::shared_ptr<GraphContexts> contexts;
  NativeGraphActivity *native_graph_slots = nullptr;
  AttemptSequence templates;
  AttemptSequence executions;
  std::uint64_t generation;
  bool native_installed = false;
  bool borrowed = false;
};
std::mutex owner_mutex;
std::shared_ptr<AttachmentOwner> owner;
RoutingEncoder routing_encoder = nullptr;

void record_native_template(AttachmentOwner &attachments, std::uint64_t identity, GraphMode mode, EventKind kind) {
  const auto source = attachments.host->source();
  auto event = Event{
      .clock_domain_id = source.clock_domain_id,
      .kind = static_cast<std::uint32_t>(kind),
      .presence = static_cast<std::uint32_t>(Presence::GraphTemplate),
      .graph_owner = source.producer,
      .graph_template = identity,
      .role = static_cast<std::uint32_t>(EventRole::FfnAgent),
      .data0 = static_cast<std::uint64_t>(mode),
      .data1 = static_cast<std::uint64_t>(GraphPhase::NativeFfn),
      .data4 = static_cast<std::uint64_t>(kind == EventKind::GraphInstallError ? GraphError::InstallFailed
                                                                               : GraphError::None),
  };
  timespec timestamp{};
  if (::clock_gettime(CLOCK_MONOTONIC, &timestamp) != 0)
    throw CollectionError(CollectionErrorCode::Io, source.producer, "Graph clock read failed");
  constexpr auto nanos_per_second = std::uint64_t{1'000'000'000};
  event.raw_time_ns =
      static_cast<std::uint64_t>(timestamp.tv_sec) * nanos_per_second + static_cast<std::uint64_t>(timestamp.tv_nsec);
  auto &buffer = attachments.host_channel->buffer();
  const auto reserved = try_reserve_host(buffer);
  if (reserved.status == ReserveStatus::Reserved)
    commit_host(buffer, reserved.token, event);
}

class GraphJob final : public ArtifactJob {
public:
  GraphJob(std::shared_ptr<AttachmentOwner> owner, GraphStructure structure, std::uint64_t sequence, bool lane,
           std::size_t index, MemoryBudget::Reservation charge)
      : owner_(std::move(owner)), charge_(std::move(charge)), structure_(std::move(structure)), sequence_(sequence),
        lane_(lane), index_(index) {}
  BatchSource source() const noexcept override { return owner_->host->source(); }
  void write(RawWriter &writer) override {
    auto document = detail::source_json(source());
    document["graph_owner"] = source().producer;
    document["template_sequence"] = sequence_;
    document["kind"] = lane_ ? "lane_service" : "primary";
    document["index"] = index_;
    auto nodes = nlohmann::ordered_json::object();
    for (const auto &[kind, count] : structure_.node_counts)
      nodes[std::to_string(static_cast<int>(kind))] = count;
    document["node_counts"] = std::move(nodes);
    document["binding_site_count"] = structure_.binding_site_count;
    document["compute_branch_count"] = structure_.compute_branch_count;
    document["delivery_branch_count"] = structure_.delivery_branch_count;
    const auto bytes = detail::dump_artifact(document, source().producer, "Graph structure", CollectionErrorCode::Io);
    const auto path = "graph/" + std::to_string(source().producer) + "." + std::to_string(sequence_) + ".json";
    writer.publish_attachment(path, std::as_bytes(std::span{bytes}), false, EvidenceClass::Graph);
    owner_->host->add_artifact(sequence_, "graph_structure", MetadataArtifactStatus::Published, path);
    owner_->host->ensure_revision();
    writer.publish_pending_metadata();
  }

private:
  std::shared_ptr<AttachmentOwner> owner_;
  MemoryBudget::Reservation charge_;
  GraphStructure structure_;
  std::uint64_t sequence_;
  bool lane_;
  std::size_t index_;
};
class RoutingJob final : public ArtifactJob {
public:
  RoutingJob(std::shared_ptr<AttachmentOwner> owner, std::vector<RoutingAttachment> records,
             MemoryBudget::Reservation charge)
      : owner_(std::move(owner)), charge_(std::move(charge)), records_(std::move(records)) {}
  BatchSource source() const noexcept override { return owner_->device->source(); }
  bool is_routing() const noexcept override { return true; }
  std::size_t routing_count() const noexcept override { return payload_published_ ? 0 : records_.size(); }
  void write(RawWriter &writer) override {
    const auto path = "routing/" + std::to_string(source().producer) + ".safetensors";
    auto failure = std::exception_ptr{};
    try {
      if (!routing_encoder)
        throw CollectionError(CollectionErrorCode::MetadataUnavailable, source().producer,
                              "Safetensors encoder is not installed");
      const auto bytes = routing_encoder(source(), records_);
      writer.publish_attachment(path, std::as_bytes(std::span{bytes}));
      payload_published_ = true;
    } catch (...) {
      failure = std::current_exception();
    }
    const auto published_path = payload_published_ ? std::optional<std::string_view>{path} : std::nullopt;
    try {
      owner_->device->add_artifact(
          1, "routing", payload_published_ ? MetadataArtifactStatus::Published : MetadataArtifactStatus::PublishFailed,
          published_path);
      owner_->device->ensure_revision();
      writer.publish_pending_metadata();
    } catch (const std::exception &secondary) {
      if (failure) {
        LOG(ERROR) << "xpool Routing metadata publication also failed: "
                   << std::string_view{secondary.what()}.substr(0, 512);
        std::rethrow_exception(failure);
      }
      failure = std::current_exception();
    }
    // Payload publication and closing index outcomes are distinct. A failed
    // payload retains its explicit outcome; an unpublished index stays unknown.
    try {
      detail::publish_routing_index(writer, source(), records_, published_path);
    } catch (const std::exception &secondary) {
      if (failure) {
        LOG(ERROR) << "xpool Routing closing index also failed: " << std::string_view{secondary.what()}.substr(0, 512);
        std::rethrow_exception(failure);
      }
      throw;
    }
    if (failure)
      std::rethrow_exception(failure);
  }

private:
  std::shared_ptr<AttachmentOwner> owner_;
  MemoryBudget::Reservation charge_;
  std::vector<RoutingAttachment> records_;
  bool payload_published_ = false;
};
} // namespace

void detail::publish_routing_index(RawWriter &writer, const BatchSource &source,
                                   std::span<const RoutingAttachment> records,
                                   std::optional<std::string_view> published_path) {
  using Json = nlohmann::ordered_json;
  auto document = source_json(source);
  document["complete"] = true;
  auto entries = Json::array();
  for (std::size_t index = 0; index < records.size(); ++index) {
    const auto &record = records[index];
    const auto key = "records." + std::to_string(index);
    entries.push_back({{"owner", source.producer},
                       {"sequence", record.sequence},
                       {"status", published_path ? "published" : "publish_failed"},
                       {"path", published_path ? Json(*published_path) : Json(nullptr)},
                       {"tensor_keys", Json::array({key + ".topk_ids", key + ".topk_weights"})},
                       {"generation", record.generation},
                       {"instance_index", record.instance_index},
                       {"invocation_sequence", record.invocation_sequence},
                       {"lane_index", record.lane_index},
                       {"lease_sequence", record.lease_sequence},
                       {"layer_ordinal", record.layer_ordinal},
                       {"publisher", source.producer},
                       {"pe", static_cast<std::uint64_t>(record.pe)},
                       {"clock_domain_id", record.clock_domain_id},
                       {"raw_publication_time_ns", record.raw_publication_time_ns},
                       {"shape", Json::array({static_cast<std::uint64_t>(record.topk_ids.size(0)),
                                              static_cast<std::uint64_t>(record.topk_ids.size(1))})},
                       {"dtypes", Json::array({"int32", "float32"})}});
  }
  document["attachments"] = std::move(entries);
  const auto bytes = dump_artifact(document, source.producer, "Routing index", CollectionErrorCode::Io);
  writer.publish_attachment("attachments." + std::to_string(source.producer) + ".json", std::as_bytes(std::span{bytes}),
                            true);
}

void install_routing_encoder(RoutingEncoder encoder) { routing_encoder = encoder; }
void prepare_attachments(std::shared_ptr<MetadataRegistry> host, std::shared_ptr<MetadataRegistry> device, int ordinal,
                         std::uint64_t generation, std::string_view graph_outdir, std::string_view routing_outdir,
                         xpool::devkit::ffn_routing_observer::MemoryDemand routing_demand,
                         std::string_view calibration_outdir) {
  const auto lock = std::lock_guard{owner_mutex};
  if (owner) {
    if (owner->host != host || owner->device != device)
      throw CollectionError(CollectionErrorCode::MetadataUnavailable, 0, "attachment owner cannot change");
    return;
  }
  auto &preparation = ProcessPreparation::singleton();
  const auto budgets = preparation.budgets();
  const auto policy = preparation.read();
  if (!budgets || !policy)
    return;
  const auto role = host->process_role();
  const auto graph_enabled = policy->graph_events() && role != xpool::RuntimeRole::AtnAgent;
  const auto routing_enabled = policy->routing_events() && role == xpool::RuntimeRole::FfnAgent &&
                               device->capabilities().routing == MetadataCapability::Enabled;
  const auto metadata_only =
      policy->routing_events() && role == xpool::RuntimeRole::FfnAgent && !routing_enabled && !graph_enabled;
  const auto calibration_enabled = policy->unified && host->capabilities().calibration == MetadataCapability::Enabled;
  if (!graph_enabled && !routing_enabled && !metadata_only && !calibration_enabled)
    return;
  auto current =
      make_budgeted_shared<AttachmentOwner>(budgets->host, MemoryKind::Control, host->source().producer, *budgets);
  current->host = host;
  current->device = device;
  current->generation = generation;
  current->service = preparation.collection_service();
  if (auto shared = current->service->device_source(device->source())) {
    current->device_channel = shared->channel;
    current->borrowed = true;
  }
  if (graph_enabled || metadata_only || calibration_enabled) {
    const auto catalog = MetadataCatalog::create(budgets->host, host->source());
    const auto info = host->initialize_catalog(catalog);
    current->host_channel = HostChannel::create(budgets->host, host->source(), info, 256, 4, 256);
    const auto raw_path = run_directory(calibration_enabled ? calibration_outdir
                                        : metadata_only     ? routing_outdir
                                                            : graph_outdir,
                                        host->source());
    if (calibration_enabled && calibration_outdir.empty())
      throw CollectionError(CollectionErrorCode::MetadataUnavailable, host->source().producer,
                            "clock sampling requires the unified output directory");
    std::shared_ptr<ClockSampler> sampler;
    if (calibration_enabled) {
      const auto sampling = preparation.sampling_budgets(host->source().producer);
      sampler = make_budgeted_shared<ClockSampler>(sampling.host, MemoryKind::Control, host->source().producer,
                                                   sampling.host, sampling.device, host->source(),
                                                   device->source().clock_domain_id, ordinal);
    }
    current->service->add_host(current->host_channel, catalog, raw_path, policy->limits.chunk_bytes);
    if (sampler)
      current->service->add_clock_sampler(std::move(sampler), raw_path);
    if (graph_enabled || metadata_only)
      current->service->register_directory(host->source(),
                                           metadata_only ? EvidenceClass::Routing : EvidenceClass::Graph, raw_path);
  }
  const auto instance_graph = graph_enabled && role == xpool::RuntimeRole::Instance;
  if (routing_enabled || graph_enabled) {
    if (routing_enabled && (routing_demand.device_bytes == 0 || routing_demand.host_bytes == 0))
      throw CollectionError(CollectionErrorCode::ResourceBudget, device->source().producer,
                            "Routing allocation demand is unknown");

    // Admit the graph pool and the shared Device Source before activating either.
    if (!current->budgets.device)
      current->budgets.device = make_budgeted_shared<MemoryBudget>(
          budgets->host, MemoryKind::Control, device->source().producer, policy->limits.device_bytes);
    const auto &device_budget = current->budgets.device;
    if (routing_enabled) {
      current->routing_host_charge =
          budgets->host->reserve(MemoryKind::Writer, routing_demand.host_bytes, device->source().producer);
      current->routing_charge =
          device_budget->reserve(MemoryKind::Events, routing_demand.device_bytes, device->source().producer);
    }
    if (instance_graph)
      current->contexts = prepare_graph_contexts(budgets->host, device_budget, ordinal, device->source().producer,
                                                 policy->limits.context_slot_capacity);
    if (!current->device_channel) {
      constexpr auto batch_capacity = std::size_t{4};
      constexpr auto frame_capacity = std::size_t{256};
      const auto catalog = MetadataCatalog::create(budgets->host, device->source());
      const auto info = device->initialize_catalog(catalog);
      const auto transport_capacity =
          instance_graph && policy->transport_events() ? policy->limits.endpoint_capacity : 0;
      current->device_channel = DeviceChannel::prepare(budgets->host, device_budget, device->source(), info, ordinal,
                                                       policy->limits.device_event_slot_capacity, batch_capacity,
                                                       frame_capacity, std::nullopt, transport_capacity);
      const auto outdir = graph_enabled ? graph_outdir : routing_outdir;
      current->service->add_device(current->device_channel, info, catalog, run_directory(outdir, device->source()),
                                   policy->limits.chunk_bytes);
    }
  }
  if (graph_enabled)
    current->service->register_directory(device->source(), EvidenceClass::Graph,
                                         run_directory(graph_outdir, device->source()));
  if (routing_enabled)
    current->service->register_directory(device->source(), EvidenceClass::Routing,
                                         run_directory(routing_outdir, device->source()));
  // Keep resource ownership reachable even if CUDA activation is uncertain.
  owner = std::move(current);
  if (!owner->borrowed && owner->device_channel)
    owner->device_channel->activate();
  if (owner->contexts)
    owner->contexts->activate();
  if (!owner->borrowed)
    owner->service->start();
}
GraphStructure make_graph_structure() {
  const auto lock = std::lock_guard{owner_mutex};
  if (!owner)
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, 0, "Graph owner is not prepared");
  return GraphStructure{&owner->graph_resource};
}
std::uint64_t submit_graph_structure(GraphStructure structure, bool lane, std::size_t index) {
  const auto lock = std::lock_guard{owner_mutex};
  if (!owner || !owner->host_channel)
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, 0, "Graph Source is not prepared");
  const auto id = owner->templates.try_next();
  if (!id)
    throw CollectionError(CollectionErrorCode::ResourceBudget, owner->host->source().producer,
                          "Graph template identities exhausted");
  const auto producer = owner->host->source().producer;
  if (lane && structure.compute_branch_count != owner->compute_templates.size())
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, producer,
                          "Lane selectable compute inventory disagrees with registered templates");

  for (const auto &metadata : {owner->host, owner->device}) {
    metadata->add_template(producer, id, lane ? "lane_service" : "primary", std::nullopt,
                           lane ? std::nullopt : std::optional<std::uint64_t>{index},
                           lane ? std::optional<std::uint64_t>{index} : std::nullopt);
    if (lane) {
      for (const auto &[signature, child] : owner->compute_templates) {
        (void)signature;
        metadata->add_compute_template(producer, id, child);
      }
    }
    metadata->ensure_revision();
  }
  if (!lane)
    owner->compute_templates[index] = id;

  const auto mode = lane ? GraphMode::LaneService : GraphMode::Replay;
  owner->native_templates.emplace_back(id, mode);
  record_native_template(*owner, id, mode, EventKind::GraphInstallBegin);
  const auto bytes = xpool::utils::checked::sum(
      std::size_t{16384}, xpool::utils::checked::prod(structure.node_counts.size(), std::size_t{256}));
  auto charge = owner->budgets.host->reserve(MemoryKind::Writer, bytes);
  owner->service->submit_artifact(
      make_budgeted_shared<GraphJob>(owner->budgets.host, MemoryKind::Control, owner->host->source().producer, owner,
                                     std::move(structure), id, lane, index, std::move(charge)));
  return id;
}

void record_native_graph_install() {
  const auto lock = std::lock_guard{owner_mutex};
  if (!owner || !owner->host_channel)
    return;
  owner->native_installed = true;
  for (const auto &[identity, mode] : owner->native_templates) {
    record_native_template(*owner, identity, mode, EventKind::GraphInstallEnd);
    record_native_template(*owner, identity, mode, EventKind::GraphTemplateInstalled);
  }
}

void record_native_graph_retirement() {
  const auto lock = std::lock_guard{owner_mutex};
  if (!owner || !owner->host_channel)
    return;
  const auto kind = owner->native_installed ? EventKind::GraphTemplateRetired : EventKind::GraphInstallError;
  for (const auto &[identity, mode] : owner->native_templates)
    record_native_template(*owner, identity, mode, kind);
  owner->native_templates.clear();
  owner->compute_templates.clear();
  owner->native_installed = false;
}

void attach_lane_graph_activity(const xpool::hooks::FfnLaneGraphBuildPostEvent::Context &lane,
                                std::uint64_t lane_template) {
  const auto lock = std::lock_guard{owner_mutex};
  auto &current = *owner;
  auto &channel = *current.device_channel;
  try {
    const auto producer = current.host->source().producer;
    const auto pe = current.device->fabric_pe(current.generation, current.device->source().producer);
    if (!pe || lane.executor_lane_index >= lane.executor_lane_count)
      throw CollectionError(CollectionErrorCode::MetadataUnavailable, producer, "invalid Graph Lane membership");

    // One lane owns both words for its entire resident launch. Its compute
    // branch completes before the resident loop can select another execution.
    if (!current.native_graph_slots) {
      const auto bytes = xpool::utils::checked::prod(lane.executor_lane_count, sizeof(NativeGraphActivity));
      current.native_graph_charge = current.budgets.device->reserve(MemoryKind::Control, bytes, producer);
      C10_CUDA_CHECK(cudaMalloc(&current.native_graph_slots, bytes));
    }
    auto templates = std::pmr::vector<std::uint64_t>{&current.graph_resource};
    for (const auto &[signature, identity] : current.compute_templates) {
      if (signature != templates.size())
        throw CollectionError(CollectionErrorCode::MetadataUnavailable, producer, "invalid Graph signature order");
      templates.push_back(identity);
    }
    insert_native_graph_activity(lane, channel.buffer_view(), current.native_graph_slots + lane.executor_lane_index,
                                 producer, current.generation, *pe, lane_template, templates, &current.graph_resource);
  } catch (const std::exception &error) {
    channel.collector().record(ExternalCounter::ContextUnavailable);
    LOG(WARNING) << "xpool Graph activity unavailable: " << error.what();
  }
}
RoutingSource routing_source() {
  const auto lock = std::lock_guard{owner_mutex};
  if (!owner || !owner->device_channel)
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, 0, "Routing Source is not prepared");
  const auto pe = owner->device->fabric_pe(owner->generation, owner->device->source().producer);
  if (!pe)
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, owner->device->source().producer,
                          "Routing Source is not a Fabric member");
  return {owner->device_channel->buffer_view(), owner->generation, *pe};
}
void record_routing_counts(std::uint64_t attempted, std::uint64_t full, std::uint64_t oversized) {
  const auto lock = std::lock_guard{owner_mutex};
  if (!owner || !owner->device_channel)
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, 0, "Routing counters have no Source");
  auto &collector = owner->device_channel->collector();
  collector.record(ExternalCounter::AttachmentAttempted, attempted);
  collector.record(ExternalCounter::AttachmentCapacityExhausted, full);
  collector.record(ExternalCounter::AttachmentPayloadOversize, oversized);
}
void record_routing_failure(ExternalCounter counter, std::uint64_t count) {
  const auto lock = std::lock_guard{owner_mutex};
  if (!owner || !owner->device_channel)
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, 0, "Routing counters have no Source");
  owner->device_channel->collector().record(counter, count);
}
[[noreturn]] void fail_routing_transfer(std::string_view operation, std::string_view cause) {
  const auto lock = std::lock_guard{owner_mutex};
  if (owner && owner->device_channel)
    owner->device_channel->collector().mark_uncertain_tail();
  throw CollectionError(CollectionErrorCode::Transfer, owner ? owner->device->source().producer : 0,
                        std::string{operation}, std::nullopt, std::string{cause});
}
MemoryBudget::Reservation admit_routing_device(std::size_t bytes) {
  const auto lock = std::lock_guard{owner_mutex};
  if (!owner || !owner->budgets.device)
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, 0, "Routing Device budget is not prepared");
  if (owner->routing_charge.bytes() != bytes)
    throw CollectionError(CollectionErrorCode::ResourceBudget, owner->device->source().producer,
                          "Routing allocation differs from complete preparation demand");
  return std::move(owner->routing_charge);
}
MemoryBudget::Reservation admit_routing_copy(std::size_t bytes) {
  const auto lock = std::lock_guard{owner_mutex};
  if (!owner)
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, 0, "Routing owner is not prepared");
  if (owner->routing_host_charge.bytes() != bytes)
    throw CollectionError(CollectionErrorCode::ResourceBudget, owner->device->source().producer,
                          "Routing Host copy differs from admitted coexistence peak");
  return std::move(owner->routing_host_charge);
}
void submit_routing_attachments(std::vector<RoutingAttachment> records, MemoryBudget::Reservation charge) {
  const auto lock = std::lock_guard{owner_mutex};
  if (!owner)
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, 0, "Routing owner is not prepared");
  owner->service->submit_artifact(make_budgeted_shared<RoutingJob>(owner->budgets.host, MemoryKind::Control,
                                                                   owner->device->source().producer, owner,
                                                                   std::move(records), std::move(charge)));
}
std::uint64_t record_host_graph(std::uint32_t kind, std::uint32_t phase, std::string_view backend,
                                std::uint64_t identity, std::uint64_t template_sequence, std::uint64_t time_ns,
                                GraphMode mode) {
  const auto lock = std::lock_guard{owner_mutex};
  if (!owner || !owner->host_channel)
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, 0, "Graph Source is not prepared");
  const auto source = owner->host->source();
  auto &channel = *owner->host_channel;
  if (channel.collector().stop_requested() || channel.buffer().progress().counts.stopped)
    return 0;
  const auto boundary = static_cast<EventKind>(kind);
  const auto call = boundary == EventKind::GraphHostCallBegin || boundary == EventKind::GraphHostCallEnd ||
                    boundary == EventKind::GraphHostCallError;
  const auto begin = boundary == EventKind::GraphCaptureBegin || boundary == EventKind::GraphHostCallBegin;
  const auto lifecycle = (boundary >= EventKind::GraphCaptureBegin && boundary <= EventKind::GraphTemplateInstalled) ||
                         (boundary >= EventKind::GraphTemplateRetired && boundary <= EventKind::GraphInstallError);
  if (owner->host->process_role() != xpool::RuntimeRole::Instance || (!lifecycle && !call) || phase < 1 || phase > 2 ||
      backend.empty() || backend.size() > 127 || begin != (identity == 0) ||
      (mode != GraphMode::Replay && !(call && mode == GraphMode::Eager && template_sequence == 0)))
    throw CollectionError(CollectionErrorCode::MetadataUnavailable, source.producer,
                          "invalid SGLang Graph boundary or identity");

  if (identity == 0) {
    identity = lifecycle ? owner->templates.try_next() : owner->executions.try_next();
    if (!identity || (!lifecycle && identity >= kDeviceGraphExecutionBase)) {
      channel.collector().fail(StopReason::IdentityExhausted);
      channel.buffer().stop();
      throw CollectionError(CollectionErrorCode::ResourceBudget, source.producer, "Graph identities exhausted");
    }
    if (lifecycle) {
      try {
        owner->host->add_template(source.producer, identity, phase == 1 ? "sglang_decode" : "sglang_prefill", backend);
        owner->host->ensure_revision();
        if (owner->contexts) {
          owner->device->add_template(source.producer, identity, phase == 1 ? "sglang_decode" : "sglang_prefill",
                                      backend);
          owner->device->ensure_revision();
        }
      } catch (...) {
        channel.collector().fail(StopReason::MetadataUnavailable);
        channel.buffer().stop();
        throw;
      }
    }
  }
  auto event =
      Event{.raw_time_ns = time_ns,
            .clock_domain_id = source.clock_domain_id,
            .kind = kind,
            .presence = lifecycle ? 1U << 3 : (1U << 4) | (template_sequence ? 1U << 3 : 0),
            .graph_owner = source.producer,
            .graph_template = lifecycle ? identity : template_sequence,
            .graph_execution = lifecycle ? 0 : identity,
            .role = 1,
            .data0 = static_cast<std::uint64_t>(mode),
            .data1 = phase,
            .data4 = static_cast<std::uint64_t>(boundary == EventKind::GraphCaptureError    ? GraphError::CaptureFailed
                                                : boundary == EventKind::GraphHostCallError ? GraphError::HostCallFailed
                                                : boundary == EventKind::GraphInstallError  ? GraphError::InstallFailed
                                                                                            : GraphError::None)};
  auto &buffer = owner->host_channel->buffer();
  const auto reserved = try_reserve_host(buffer);
  if (reserved.status == ReserveStatus::Reserved)
    commit_host(buffer, reserved.token, event);
  return identity;
}
bool begin_graph_device(std::uint64_t execution, std::uint64_t graph_template, GraphPhase phase, GraphMode mode) {
  const auto lock = std::lock_guard{owner_mutex};
  if (!owner || !owner->contexts)
    return false;

  auto &collector = owner->device_channel->collector();
  if (collector.stop_requested())
    return false;
  try {
    if (owner->contexts->begin(owner->host->source().producer, execution, graph_template, phase, mode,
                               owner->device_channel->buffer_view()))
      return true;

  } catch (...) {
    collector.record(ExternalCounter::ContextUnavailable, 1);
    throw;
  }
  collector.record(ExternalCounter::ContextUnavailable, 1);
  return false;
}

void end_graph_device(std::uint64_t execution) {
  const auto lock = std::lock_guard{owner_mutex};
  if (owner && owner->contexts)
    owner->contexts->end(execution);
}

bool bind_graph_replay(std::uintptr_t graph, std::uintptr_t executable, std::uintptr_t stream, bool install) {
  const auto lock = std::lock_guard{owner_mutex};
  if (!owner || !owner->contexts || !ProcessPreparation::singleton().read()->transport_events())
    return false;
  const auto current = current_graph_context(reinterpret_cast<cudaStream_t>(stream));
  if (install && !current.slot)
    return false;

  try {
    return xpool::transport::bind_graph_transport_context(reinterpret_cast<cudaGraph_t>(graph),
                                                          reinterpret_cast<cudaGraphExec_t>(executable),
                                                          install ? current : GraphContextRef{}, *owner->budgets.host);
  } catch (...) {
    // A partial update can leave old node parameters in the executable.
    // Revoke this generation before production can launch it again.
    owner->contexts->cancel(current.generation);
    owner->device_channel->collector().record(ExternalCounter::ContextUnavailable);
    throw;
  }
}

bool finish_attachments(bool producers_retired) {
  const auto lock = std::lock_guard{owner_mutex};
  if (!owner)
    return true;
  auto &preparation = ProcessPreparation::singleton();
  const auto wait = std::chrono::milliseconds{preparation.read()->limits.shutdown_wait_ms};
  const auto deadline = preparation.begin_retirement(wait);
  if (owner->contexts) {
    // Graph-only observation also has Device users after the Host call returns.
    constexpr auto completion_poll_interval = std::chrono::milliseconds{1};
    if (!producers_retired || xpool::utils::wait::until(
                                  deadline, [&] { return owner->contexts->drained(); }, completion_poll_interval) !=
                                  xpool::utils::wait::Status::Ready)
      return false;
  }
  if (owner->borrowed) {
    if (!producers_retired || !owner->service->joined())
      return false;
  } else {
    if (!owner->service->shutdown(deadline, producers_retired, wait))
      return false;
  }

  if (owner->contexts)
    owner->contexts->retire();
  if (owner->native_graph_slots) {
    const auto guard = c10::cuda::CUDAGuard{static_cast<c10::DeviceIndex>(owner->device_channel->device_index())};
    C10_CUDA_CHECK(cudaFree(owner->native_graph_slots));
    owner->native_graph_slots = nullptr;
  }
  const auto service = owner->service;
  owner.reset();
  service->rethrow_failure();
  return true;
}
} // namespace xpool::devkit::timeline
