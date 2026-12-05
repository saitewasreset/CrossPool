#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

#include <xpool/devkit/timeline/graphidentity.hpp>

namespace timeline = xpool::devkit::timeline;

TEST(TimelineGraphIdentityTest, HostAndDeviceExecutionsHaveDisjointFreshIdentities) {
  auto host = timeline::GraphExecutionSequence{timeline::GraphExecutionDomain::Host};
  auto device = timeline::GraphExecutionSequence{timeline::GraphExecutionDomain::Device};
  EXPECT_EQ(host.try_next(), 1U);
  EXPECT_EQ(device.try_next(), (std::uint64_t{1} << 63) + 1);
  EXPECT_EQ(host.try_next(), 2U);
  EXPECT_EQ(device.try_next(), (std::uint64_t{1} << 63) + 2);
  EXPECT_FALSE(host.exhausted());
  EXPECT_FALSE(device.exhausted());
}

TEST(TimelineGraphIdentityTest, BothDomainsIssueTheirLastIdentityOnceAndNeverWrap) {
  const auto limit = (std::uint64_t{1} << 63) - 1;
  auto host = timeline::GraphExecutionSequence{timeline::GraphExecutionDomain::Host, limit - 1};
  auto device = timeline::GraphExecutionSequence{timeline::GraphExecutionDomain::Device, limit - 1};
  EXPECT_EQ(host.try_next(), limit);
  EXPECT_EQ(device.try_next(), std::numeric_limits<std::uint64_t>::max());
  for (auto attempt = 0; attempt < 3; ++attempt) {
    EXPECT_EQ(host.try_next(), 0U);
    EXPECT_EQ(device.try_next(), 0U);
  }
  EXPECT_TRUE(host.exhausted());
  EXPECT_TRUE(device.exhausted());
}

TEST(TimelineGraphIdentityTest, OversizedRetainedCounterCannotProduceAnAlias) {
  auto host =
      timeline::GraphExecutionSequence{timeline::GraphExecutionDomain::Host, std::numeric_limits<std::uint64_t>::max()};
  auto device = timeline::GraphExecutionSequence{timeline::GraphExecutionDomain::Device, std::uint64_t{1} << 63};
  EXPECT_EQ(host.try_next(), 0U);
  EXPECT_EQ(device.try_next(), 0U);
  EXPECT_TRUE(host.exhausted());
  EXPECT_TRUE(device.exhausted());
}
