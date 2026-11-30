#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <xpool/devkit/timeline/digest.hpp>
#include <xpool/devkit/timeline/metaregistry.hpp>

namespace timeline = xpool::devkit::timeline;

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
  EXPECT_EQ(first.sha256, timeline::sha256(bytes));
  metadata->add_artifact(2, "routing", timeline::MetadataArtifactStatus::Missing);
  const auto next = metadata->ensure_revision();
  EXPECT_EQ(next.revision, 2U);
  EXPECT_EQ(next.sha256, timeline::sha256(next.bytes));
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
  const auto text = std::string{reinterpret_cast<const char *>(bytes.data()), bytes.size()};
  EXPECT_NE(text.find("\"contract_version\":7,"), text.npos);
  EXPECT_EQ(text.find("arena_handle_suffix"), text.npos);
  EXPECT_NE(
      text.find(
          R"("endpoints":[{"owner_producer":2,"endpoint_sequence":1,"generation":1,"instance_index":0,"instance_rank":0,"model_id":"test/test-model","sites":[{"producer":3,"site":"instance"},{"producer":2,"site":"atnagent"}]}])"),
      text.npos);
  EXPECT_NO_THROW(metadata->add_endpoint(2, 1, 1, 0, 0, "test/test-model", "0123456789abcdef", 3));
  EXPECT_THROW(metadata->add_endpoint(2, 1, 1, 0, 0, "test/test-model", "fedcba9876543210", 3),
               timeline::CollectionError);
}
