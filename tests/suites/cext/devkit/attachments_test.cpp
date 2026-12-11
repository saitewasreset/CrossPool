#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include <ATen/ops/empty.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <unistd.h>

#include <xpool/devkit/timeline/artifactjson.hpp>

namespace timeline = xpool::devkit::timeline;

namespace {
nlohmann::json read_json(const std::filesystem::path &path) {
  auto stream = std::ifstream{path};
  return nlohmann::json::parse(stream);
}
} // namespace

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

TEST(TimelineAttachmentTest, RoutingIndexUsesMetadataReserveAfterPayloadAdmissionFails) {
  auto pattern = std::string{"/tmp/xpool-routing-quota-XXXXXX"};
  ASSERT_NE(::mkdtemp(pattern.data()), nullptr);
  const auto root = std::filesystem::path{pattern};
  const auto source = timeline::BatchSource{.producer = 7, .clock_domain_id = 8};
  const auto host = timeline::MemoryBudget::create(8 << 20);
  const auto catalog = timeline::MetadataCatalog::create(host, source);
  constexpr auto metadata_reserve = std::size_t{4096};
  auto disk = timeline::DiskBudget{metadata_reserve + 1, metadata_reserve};
  auto writer = timeline::RawWriter{*catalog, root, *host, disk};

  // A failed payload admission creates no extent and leaves the close reserve.
  const auto payload = std::string_view{"payload"};
  EXPECT_THROW(writer.publish_attachment("routing/7.safetensors", std::as_bytes(std::span{payload})),
               timeline::CollectionError);
  EXPECT_EQ(disk.report().used, 0U);
  EXPECT_FALSE(std::filesystem::exists(root / "routing/7.safetensors.tmp"));
  timeline::detail::publish_routing_index(writer, source, {}, std::nullopt);
  const auto index = root / "attachments.7.json";
  EXPECT_EQ(disk.report().used, std::filesystem::file_size(index));
  EXPECT_TRUE(read_json(index).at("complete").get<bool>());
  std::filesystem::remove_all(root);
}
