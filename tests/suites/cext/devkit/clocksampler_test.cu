#include <cstdlib>
#include <filesystem>
#include <thread>

#include <gtest/gtest.h>
#include <unistd.h>

#include <xpool/devkit/timeline/metaregistry.hpp>
#include <xpool/devkit/timeline/service.hpp>

namespace timeline = xpool::devkit::timeline;
using namespace std::chrono_literals;

TEST(ClockSamplerTest, PublishesRealSamplesThroughSharedWriter) {
  auto directory = std::to_array("/tmp/xpool-clock-sampling-XXXXXX");
  ASSERT_NE(::mkdtemp(directory.data()), nullptr);
  const auto retained = std::getenv("XPOOL_TEST_CLOCK_ARTIFACTS");
  const auto outdir = std::filesystem::path{retained ? retained : directory.data()};
  const auto host = timeline::MemoryBudget::create(32 << 20);
  const auto device = timeline::MemoryBudget::create(4096);
  const auto disk = std::make_shared<timeline::DiskBudget>(8 << 20, 1 << 20);
  const auto run = timeline::parse_identity_uuid("11111111-1111-4111-8111-111111111111");
  const auto source = timeline::BatchSource{run, 1, 1};
  const auto gpu = timeline::BatchSource{run, 2, 2};
  const auto process = timeline::RegisteredProcess{
      .process = {.creation_id = timeline::parse_identity_uuid("22222222-2222-4222-8222-222222222222"),
                  .host_creation_id = timeline::parse_identity_uuid("33333333-3333-4333-8333-333333333333"),
                  .pid = static_cast<std::uint64_t>(::getpid()),
                  .runtime_role = xpool::RuntimeRole::FfnAgent},
      .host = source};
  const auto capabilities = timeline::MetadataCapabilities{.calibration = timeline::MetadataCapability::Enabled};
  const auto registry =
      timeline::MetadataRegistry::create(host, source, timeline::make_collection_policy({}, {}), capabilities);
  cudaDeviceProp properties{};
  ASSERT_EQ(cudaGetDeviceProperties(&properties, 0), cudaSuccess);
  timeline::IdentityUuid uuid{};
  for (std::size_t index = 0; index < uuid.size(); ++index)
    uuid[index] = static_cast<std::byte>(properties.uuid.bytes[index]);
  const auto physical = timeline::format_identity_uuid(uuid);
  registry->add_device(process, gpu, 0, std::string{"GPU-"} + std::string{physical.begin(), physical.end()}, 1);
  const auto catalog = timeline::MetadataCatalog::create(host, source);
  const auto channel = timeline::HostChannel::create(host, source, registry->initialize_catalog(catalog), 64, 4, 64);
  const auto service = timeline::CollectionService::create(host, disk, 1, 100ms);
  service->add_host(channel, catalog, outdir, 16384);
  service->add_clock_sampler(std::make_shared<timeline::ClockSampler>(host, device, source, gpu.clock_domain_id, 0),
                             outdir);
  service->start();
  std::this_thread::sleep_for(1400ms);
  ASSERT_TRUE(service->shutdown(timeline::ClockSampler::Clock::now() + 4s, true));
  ASSERT_NO_THROW(service->rethrow_failure());
  const auto quality = timeline::quality(channel->collector());
  EXPECT_TRUE(quality.exact_totals);
  EXPECT_GE(quality.counters.sample_attempted, 10U);
  EXPECT_EQ(quality.counters.sample_failed, 0U);
  EXPECT_EQ(quality.counters.sample_attempted, quality.counters.exported);
  EXPECT_TRUE(std::filesystem::exists(outdir / "chunks/1/1.xpool"));
  EXPECT_TRUE(std::filesystem::exists(outdir / "final.1.json"));
  std::filesystem::remove_all(directory.data());
}

TEST(ClockSamplerTest, DeadlineReportsFailureWithoutDuplicatingOutcome) {
  const auto host = timeline::MemoryBudget::create(1 << 20);
  const auto device = timeline::MemoryBudget::create(4096);
  const auto initial_device_bytes = device->report().used;
  const auto source = timeline::BatchSource{.producer = 1, .clock_domain_id = 1};
  const auto channel = timeline::HostChannel::create(host, source, {.metadata_revision = 1}, 8, 2, 8);
  auto sampler = timeline::ClockSampler{host, device, source, 2, 0};
  const auto unlimited = timeline::ClockSampler::Clock::time_point::max();
  sampler.tick(*channel, 100ms, false, false, unlimited);
  EXPECT_TRUE(sampler.pending());
  const auto expired = timeline::ClockSampler::Clock::now();
  do {
    sampler.tick(*channel, 100ms, true, false, expired);
    std::this_thread::yield();
  } while (sampler.pending());
  const auto counters = timeline::quality(channel->collector()).counters;
  EXPECT_EQ(counters.sample_attempted, 1U);
  EXPECT_EQ(counters.sample_failed, 1U);
  EXPECT_EQ(device->report().used - initial_device_bytes, sizeof(std::uint64_t));
  auto &collector = channel->collector();
  ASSERT_EQ(collector.collect_host(channel->buffer(), channel->info()), 1U);
  const auto result = timeline::poll(collector, 1);
  ASSERT_EQ(result.events.size(), 1U);
  EXPECT_EQ(result.events.front().kind, 601U);
  EXPECT_EQ(result.events.front().data1, 0U);
  EXPECT_EQ(result.events.front().data2, 4U);
  EXPECT_EQ(result.events.front().data4, 1U);
  collector.report(result.token.value(), {.exported = 1});
  timeline::release(collector, result.token.value());
}

TEST(ClockSamplerTest, HostCapacityLossKeepsSamplingAttemptNumbers) {
  const auto host = timeline::MemoryBudget::create(1 << 20);
  const auto device = timeline::MemoryBudget::create(4096);
  const auto source = timeline::BatchSource{.producer = 1, .clock_domain_id = 1};
  const auto channel = timeline::HostChannel::create(host, source, {.metadata_revision = 1}, 1, 2, 1);
  auto sampler = timeline::ClockSampler{host, device, source, 2, 0};
  const auto unlimited = timeline::ClockSampler::Clock::time_point::max();
  for (std::size_t index = 0; index < 2; ++index) {
    sampler.tick(*channel, 1ms, false, false, unlimited);
    EXPECT_TRUE(sampler.pending());
    // Pause periodic submissions while observing this attempt to completion.
    do {
      sampler.tick(*channel, 1h, false, false, unlimited);
      std::this_thread::yield();
    } while (sampler.pending());
    std::this_thread::sleep_for(2ms);
  }
  const auto source_counts = channel->buffer().quiescent_counts();
  EXPECT_EQ(source_counts.committed, 1U);
  EXPECT_EQ(source_counts.dropped_full, 1U);
  EXPECT_EQ(timeline::quality(channel->collector()).counters.sample_attempted, 2U);
}
