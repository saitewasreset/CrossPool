#include <algorithm>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <xpool/devkit/timeline/metaregistry.hpp>

namespace timeline = xpool::devkit::timeline;

namespace {
std::string_view as_text(std::span<const std::byte> bytes) {
  return {reinterpret_cast<const char *>(bytes.data()), bytes.size()};
}
} // namespace

TEST(TimelineMetadataTest, FirstRevisionBindingRequiresCurrentExactBytes) {
  const auto budget = timeline::MemoryBudget::create(32 << 20);
  const auto run = timeline::parse_identity_uuid("11111111-1111-4111-8111-111111111111");
  const auto source = timeline::BatchSource{run, 1, 1};
  const auto metadata =
      timeline::MetadataRegistry::create(budget, source, timeline::make_collection_policy({}, {}), {});
  metadata->add_host(
      {.process = {.creation_id = timeline::parse_identity_uuid("22222222-2222-4222-8222-222222222222"),
                   .host_creation_id = timeline::parse_identity_uuid("55555555-5555-4555-8555-555555555555"),
                   .pid = 101,
                   .runtime_role = xpool::RuntimeRole::Instance},
       .host = source});
  const auto preview = metadata->document(1);
  ASSERT_FALSE(preview.empty());
  ASSERT_EQ(preview.back(), std::byte{'\n'});
  auto changed = std::vector<std::byte>{preview.begin(), preview.end()};
  changed.push_back(std::byte{'\n'});
  const auto other = timeline::MetadataCatalog::create(budget, source, 1);
  other->append(1, changed);
  EXPECT_THROW(metadata->bind_catalog(other), timeline::CollectionError);

  const auto stale = timeline::MetadataCatalog::create(budget, source, 1);
  stale->append(1, preview);
  metadata->add_artifact(1, "routing", timeline::MetadataArtifactStatus::Missing);
  EXPECT_THROW(metadata->bind_catalog(stale), timeline::CollectionError);

  const auto current = timeline::MetadataCatalog::create(budget, source, 2);
  const auto bytes = metadata->document(1);
  const auto first = current->append(1, bytes);
  ASSERT_NO_THROW(metadata->bind_catalog(current));
  EXPECT_TRUE(std::ranges::equal(first.bytes, bytes));
  metadata->add_artifact(2, "routing", timeline::MetadataArtifactStatus::Missing);
  const auto next = metadata->ensure_revision();
  EXPECT_EQ(next.revision, 2U);
}

TEST(TimelineMetadataTest, EndpointSerializationExcludesInternalArenaSuffixAndRetainsPairingChecks) {
  const auto budget = timeline::MemoryBudget::create(32 << 20);
  const auto run = timeline::parse_identity_uuid("11111111-1111-4111-8111-111111111111");
  const auto host = timeline::parse_identity_uuid("55555555-5555-4555-8555-555555555555");
  const auto source = timeline::BatchSource{run, 3, 2};
  const auto metadata =
      timeline::MetadataRegistry::create(budget, source, timeline::make_collection_policy({}, {}), {});
  const auto process = [&](std::string_view creation, std::uint64_t pid, xpool::RuntimeRole role,
                           std::uint64_t producer) {
    return timeline::RegisteredProcess{.process = {.creation_id = timeline::parse_identity_uuid(creation),
                                                   .host_creation_id = host,
                                                   .pid = pid,
                                                   .runtime_role = role},
                                       .host = {run, producer, 1}};
  };
  metadata->add_device(process("22222222-2222-4222-8222-222222222222", 101, xpool::RuntimeRole::Instance, 1), source, 0,
                       "GPU-fixture-attention", 1);
  metadata->add_device(process("33333333-3333-4333-8333-333333333333", 102, xpool::RuntimeRole::AtnAgent, 9),
                       {run, 2, 3}, 0, "GPU-fixture-attention", 1);
  metadata->add_device(process("44444444-4444-4444-8444-444444444444", 103, xpool::RuntimeRole::FfnAgent, 4),
                       {run, 5, 4}, 0, "GPU-fixture-ffn", 1);
  metadata->add_generation(1, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", 1, 1, true);
  metadata->add_model(1, 0, "test/test-model", 1, 1);
  metadata->add_pe_member(1, 0, 9, 2);
  metadata->add_pe_member(1, 1, 4, 5);
  metadata->add_endpoint(2, 1, 1, 0, 0, "test/test-model", "0123456789abcdef", 3);
  const auto bytes = metadata->document(1);
  const auto document = nlohmann::json::parse(as_text(bytes));
  EXPECT_EQ(document.at("contract_version"), 8);
  EXPECT_EQ(
      document.at("endpoints"),
      nlohmann::json::parse(
          R"([{"owner_producer":2,"endpoint_sequence":1,"generation":1,"instance_index":0,"instance_rank":0,"model_id":"test/test-model","sites":[{"producer":3,"site":"instance"},{"producer":2,"site":"atnagent"}]}])"));
  EXPECT_FALSE(document.at("generations").at(0).at("model_topologies").at(0).contains("ffn_tp_size"));
  EXPECT_NO_THROW(metadata->add_endpoint(2, 1, 1, 0, 0, "test/test-model", "0123456789abcdef", 3));
  EXPECT_THROW(metadata->add_endpoint(2, 1, 1, 0, 0, "test/test-model", "fedcba9876543210", 3),
               timeline::CollectionError);
}

TEST(TimelineMetadataTest, EncodesTextAndUnsignedValuesWithinTheExactCapacity) {
  const auto budget = timeline::MemoryBudget::create(32 << 20);
  const auto run = timeline::parse_identity_uuid("11111111-1111-4111-8111-111111111111");
  const auto source = timeline::BatchSource{run, 1, 1};
  constexpr auto max_pid = std::numeric_limits<std::uint64_t>::max();
  const auto path = std::string{"graph/quote\"-slash\\-tab\t-\xe5\x9b\xbe.json"};
  const auto make_registry = [&](timeline::MetadataLimits limits) {
    const auto registry =
        timeline::MetadataRegistry::create(budget, source, timeline::make_collection_policy({}, {}), {}, limits);
    registry->add_host(
        {.process = {.creation_id = timeline::parse_identity_uuid("22222222-2222-4222-8222-222222222222"),
                     .host_creation_id = timeline::parse_identity_uuid("55555555-5555-4555-8555-555555555555"),
                     .pid = max_pid,
                     .runtime_role = xpool::RuntimeRole::Instance},
         .host = source});
    registry->add_artifact(1, "graph_structure", timeline::MetadataArtifactStatus::Published, path);
    registry->add_artifact(2, "routing", timeline::MetadataArtifactStatus::Missing);
    return registry;
  };
  const auto original = make_registry({});
  const auto bytes = original->document(1);
  const auto document = nlohmann::json::parse(as_text(bytes));
  EXPECT_EQ(document.at("run_id"), "11111111-1111-4111-8111-111111111111");
  const auto &pid = document.at("process").at("pid");
  ASSERT_TRUE(pid.is_number_unsigned());
  EXPECT_EQ(pid.get<std::uint64_t>(), max_pid);
  EXPECT_EQ(document.at("artifacts").at(0).at("path"), path);
  EXPECT_TRUE(document.at("artifacts").at(1).at("path").is_null());
  EXPECT_EQ(document.at("generations"), nlohmann::json::array());
  EXPECT_EQ(document.at("graph_templates"), nlohmann::json::array());

  const auto exact = make_registry({.document_bytes = bytes.size()});
  EXPECT_EQ(as_text(exact->document(1)), as_text(bytes));
  const auto insufficient = make_registry({.document_bytes = bytes.size() - 1});
  try {
    (void)insufficient->document(1);
    FAIL() << "metadata exceeded its admitted capacity";
  } catch (const timeline::CollectionError &error) {
    EXPECT_EQ(error.code(), timeline::CollectionErrorCode::ResourceBudget);
    EXPECT_EQ(error.producer(), source.producer);
  }

  const auto catalog = timeline::MetadataCatalog::create(budget, source);
  original->initialize_catalog(catalog);
  original->add_artifact(3, "graph_structure", timeline::MetadataArtifactStatus::Published, "graph/\xff.json");
  try {
    (void)original->append_revision();
    FAIL() << "metadata accepted an invalid UTF-8 path";
  } catch (const timeline::CollectionError &error) {
    EXPECT_EQ(error.code(), timeline::CollectionErrorCode::MetadataUnavailable);
    EXPECT_EQ(error.producer(), source.producer);
    EXPECT_FALSE(error.root_cause().empty());
  }
  EXPECT_EQ(catalog->size(), 1);
}
