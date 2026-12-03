#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include <ATen/ops/empty.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <unistd.h>

#include <xpool/debug/options.hpp>
#include <xpool/devkit/timeline/artifactjson.hpp>
#include <xpool/devkit/timeline/attachments.hpp>
#include <xpool/devkit/timeline/preparation.hpp>

namespace timeline = xpool::devkit::timeline;

namespace {
nlohmann::json read_json(const std::filesystem::path &path) {
  auto stream = std::ifstream{path};
  return nlohmann::json::parse(stream);
}
} // namespace

TEST(TimelineAttachmentTest, PublishesStructureAndRegisteredTemplateOnSharedWriter) {
  auto directory = std::array<char, 64>{};
  const auto pattern = std::string{"/tmp/xpool-b1-attachments-XXXXXX"};
  std::copy(pattern.begin(), pattern.end(), directory.begin());
  ASSERT_NE(::mkdtemp(directory.data()), nullptr);
  const auto outdir = std::filesystem::path{directory.data()};
  auto observers = xpool::debug::Options{};
  observers.graph_observer.enable = true;
  auto &preparation = timeline::ProcessPreparation::singleton();
  const auto policy = timeline::make_collection_policy({}, observers);
  preparation.configure(policy);
  const auto budgets = preparation.budgets();
  ASSERT_TRUE(budgets.has_value());
  const auto run = timeline::parse_identity_uuid("11111111-1111-4111-8111-111111111111");
  const auto host_source = timeline::BatchSource{run, 1, 1};
  const auto device_source = timeline::BatchSource{run, 2, 2};
  const auto process = timeline::RegisteredProcess{
      .process = {.creation_id = timeline::parse_identity_uuid("22222222-2222-4222-8222-222222222222"),
                  .host_creation_id = timeline::parse_identity_uuid("33333333-3333-4333-8333-333333333333"),
                  .pid = static_cast<std::uint64_t>(::getpid()),
                  .runtime_role = xpool::RuntimeRole::FfnAgent},
      .host = host_source};
  const auto capabilities = timeline::MetadataCapabilities{.graph = timeline::MetadataCapability::Enabled};
  const auto host = timeline::MetadataRegistry::create(budgets->host, host_source, policy, capabilities);
  const auto device = timeline::MetadataRegistry::create(budgets->host, device_source, policy, capabilities);
  for (const auto &registry : {host, device})
    registry->add_device(process, device_source, 0, "GPU-44444444-4444-4444-8444-444444444444", 1);
  timeline::prepare_attachments(host, device, 0, 1, outdir.native(), "", {});
  auto primary = timeline::make_graph_structure();
  primary.node_counts[cudaGraphNodeTypeKernel] = 2;
  primary.binding_site_count = 3;
  timeline::submit_graph_structure(std::move(primary), false, 0);
  auto lane = timeline::make_graph_structure();
  lane.compute_branch_count = 1;
  lane.delivery_branch_count = 2;
  timeline::submit_graph_structure(std::move(lane), true, 0);
  ASSERT_TRUE(timeline::finish_attachments(true));
  const auto root = outdir / "timeline.11111111-1111-4111-8111-111111111111";
  const auto primary_json = read_json(root / "graph/1.1.json");
  EXPECT_EQ(primary_json.at("kind"), "primary");
  EXPECT_EQ(primary_json.at("node_counts").at(std::to_string(cudaGraphNodeTypeKernel)), 2);
  EXPECT_EQ(primary_json.at("binding_site_count"), 3);
  const auto lane_json = read_json(root / "graph/1.2.json");
  EXPECT_EQ(lane_json.at("kind"), "lane_service");
  EXPECT_EQ(lane_json.at("node_counts"), nlohmann::json::object());
  EXPECT_EQ(lane_json.at("compute_branch_count"), 1);
  EXPECT_EQ(lane_json.at("delivery_branch_count"), 2);
  EXPECT_TRUE(std::filesystem::exists(root / "chunks/1/1.xpool"));
  auto found = false;
  for (const auto &entry : std::filesystem::directory_iterator{root}) {
    if (!entry.path().filename().string().starts_with("metadata."))
      continue;
    const auto metadata = read_json(entry.path());
    const auto &artifacts = metadata.at("artifacts");
    if (artifacts.size() == 2) {
      EXPECT_EQ(artifacts.at(0).at("kind"), "graph_structure");
      EXPECT_EQ(artifacts.at(1).at("path"), "graph/1.2.json");
      EXPECT_EQ(metadata.at("graph_templates").at(1).at("compute_templates"), nlohmann::json::array({1}));
      found = true;
    }
  }
  EXPECT_TRUE(found);
  std::filesystem::remove_all(outdir);
}

TEST(TimelineAttachmentTest, PublishesRoutingIndexForBothPayloadOutcomes) {
  auto pattern = std::string{"/tmp/xpool-routing-index-XXXXXX"};
  ASSERT_NE(::mkdtemp(pattern.data()), nullptr);
  const auto outdir = std::filesystem::path{pattern};
  const auto source = timeline::BatchSource{.producer = 7, .clock_domain_id = 8};
  const auto budget = timeline::MemoryBudget::create(8 << 20);
  const auto catalog = timeline::MetadataCatalog::create(budget, source);
  const auto record = timeline::RoutingAttachment{.sequence = 12,
                                                  .generation = 2,
                                                  .instance_index = 0,
                                                  .invocation_sequence = 3,
                                                  .lane_index = 0,
                                                  .lease_sequence = 4,
                                                  .layer_ordinal = 5,
                                                  .pe = 1,
                                                  .clock_domain_id = 8,
                                                  .raw_publication_time_ns = 9,
                                                  .topk_ids = at::empty({2, 3}, at::kInt),
                                                  .topk_weights = at::empty({2, 3}, at::kFloat)};
  for (const auto published : {false, true}) {
    const auto root = outdir / (published ? "published" : "failed");
    auto disk = timeline::DiskBudget{1 << 20, 4096};
    auto writer = timeline::RawWriter{*catalog, root, *budget, disk};
    constexpr auto payload_path = std::string_view{"routing/7.safetensors"};
    if (published) {
      const auto payload = std::string_view{"payload"};
      writer.publish_attachment(payload_path, std::as_bytes(std::span{payload}));
    }
    timeline::detail::publish_routing_index(writer, source, std::span{&record, 1},
                                            published ? std::optional{payload_path} : std::nullopt);
    const auto index = read_json(root / "attachments.7.json");
    EXPECT_EQ(index.at("producer_id"), 7);
    EXPECT_EQ(index.at("complete"), true);
    ASSERT_EQ(index.at("attachments").size(), 1);
    const auto &entry = index.at("attachments").at(0);
    EXPECT_EQ(entry.at("sequence"), 12);
    EXPECT_EQ(entry.at("lease_sequence"), 4);
    EXPECT_EQ(entry.at("status"), published ? "published" : "publish_failed");
    if (published)
      EXPECT_EQ(entry.at("path"), payload_path);
    else
      EXPECT_TRUE(entry.at("path").is_null());
    EXPECT_EQ(entry.at("tensor_keys"), nlohmann::json::array({"records.0.topk_ids", "records.0.topk_weights"}));
    EXPECT_EQ(entry.at("shape"), nlohmann::json::array({2, 3}));
    EXPECT_EQ(entry.at("dtypes"), nlohmann::json::array({"int32", "float32"}));
  }
  std::filesystem::remove_all(outdir);
}
