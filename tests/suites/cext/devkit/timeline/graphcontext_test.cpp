#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>

#include <gtest/gtest.h>

#include <xpool/arena.hpp>
#include <xpool/devkit/timeline/graphcontext.hpp>
#include <xpool/devkit/timeline/graphidentity.hpp>

namespace timeline = xpool::devkit::timeline;

namespace {
timeline::RegisteredProcess registered_graph_owner() {
  return {.process = {.creation_id = {std::byte{2}},
                      .host_creation_id = {std::byte{3}},
                      .pid = 123,
                      .runtime_role = xpool::RuntimeRole::Instance},
          .host = {.run_id = {std::byte{1}}, .producer = 7, .clock_domain_id = 1}};
}
} // namespace

TEST(TimelineGraphContextTest, FullPoolPreservesLiveFactsAndDoesNotStopExecutionIdentities) {
  const auto budget = timeline::MemoryBudget::create(32768);
  const auto pool = timeline::GraphContextPool::create(budget, registered_graph_owner(), 2);
  auto executions = timeline::GraphExecutionSequence{timeline::GraphExecutionDomain::Host};
  const auto first_input = timeline::GraphContextInput{executions.try_next(), 4, 1};
  const auto first = pool->try_reserve(first_input);
  ASSERT_TRUE(first);
  // The same Stream can have multiple queued executions; each still owns a slot.
  const auto second = pool->try_reserve({executions.try_next(), 4, 1});
  ASSERT_TRUE(second);
  EXPECT_NE(first->index(), second->index());
  const auto before = budget->report();
  EXPECT_FALSE(pool->try_reserve({executions.try_next(), 4, 2}));
  EXPECT_EQ(pool->description(*first), first_input);
  EXPECT_EQ(budget->report(), before);
  EXPECT_EQ(executions.try_next(), 4U);
  pool->cancel(*first);
  pool->cancel(*second);
}

TEST(TimelineGraphContextTest, CancellationConsumesGenerationAndOldTokensCannotAffectReuse) {
  const auto pool =
      timeline::GraphContextPool::create(timeline::MemoryBudget::create(32768), registered_graph_owner(), 1);
  const auto first = pool->try_reserve({1, 4, 1});
  ASSERT_TRUE(first);
  pool->cancel(*first);
  const auto second = pool->try_reserve({2, 4, 2});
  ASSERT_TRUE(second);
  EXPECT_EQ(first->index(), second->index());
  EXPECT_GT(second->generation(), first->generation());
  EXPECT_THROW(pool->description(*first), timeline::CollectionError);
  EXPECT_THROW(pool->cancel(*first), timeline::CollectionError);
  EXPECT_THROW(pool->submit(*first), timeline::CollectionError);
  EXPECT_EQ(pool->description(*second), (timeline::GraphContextInput{2, 4, 2}));
  pool->cancel(*second);
}

TEST(TimelineGraphContextTest, ForeignOwnersWithEqualSlotAndGenerationRemainIsolated) {
  const auto budget = timeline::MemoryBudget::create(32768);
  const auto first = timeline::GraphContextPool::create(budget, registered_graph_owner(), 1);
  auto other_owner = registered_graph_owner();
  other_owner.host.producer = 9;
  other_owner.process.creation_id[0] = std::byte{9};
  other_owner.process.runtime_role = xpool::RuntimeRole::FfnAgent;
  const auto second = timeline::GraphContextPool::create(budget, other_owner, 1);
  const auto a = first->try_reserve({1, 4, 1});
  const auto b = second->try_reserve({1, 4, 1});
  ASSERT_TRUE(a);
  ASSERT_TRUE(b);
  EXPECT_EQ(a->index(), b->index());
  EXPECT_EQ(a->generation(), b->generation());
  EXPECT_THROW(second->submit(*a), timeline::CollectionError);
  EXPECT_THROW(first->description(*b), timeline::CollectionError);
  first->cancel(*a);
  second->cancel(*b);
}

TEST(TimelineGraphContextTest, StopAndHostReturnDoNotRetireSubmittedWork) {
  const auto budget = timeline::MemoryBudget::create(32768);
  const auto pool = timeline::GraphContextPool::create(budget, registered_graph_owner(), 1);
  const auto token = pool->try_reserve({1, 0, 1});
  ASSERT_TRUE(token);
  EXPECT_THROW(pool->retire(*token, true), timeline::CollectionError);
  EXPECT_THROW(pool->mark_uncertain(*token), timeline::CollectionError);
  pool->submit(*token);
  EXPECT_THROW(pool->submit(*token), timeline::CollectionError);
  EXPECT_THROW(pool->cancel(*token), timeline::CollectionError);
  pool->stop();
  const auto before = budget->report();
  EXPECT_FALSE(pool->retire(*token, false));
  EXPECT_EQ(pool->report().submitted, 1U);
  EXPECT_EQ(budget->report(), before);
  EXPECT_FALSE(pool->try_reserve({2, 0, 1}));
  EXPECT_TRUE(pool->retire(*token, true));
  EXPECT_EQ(pool->report().submitted, 0U);
  EXPECT_THROW(pool->retire(*token, true), timeline::CollectionError);
  // Free slots do not free the retained fixed table or its shared control block.
  EXPECT_EQ(budget->report(), before);
}

TEST(TimelineGraphContextTest, UnknownCompletionRetainsOwnershipUntilExplicitProof) {
  const auto budget = timeline::MemoryBudget::create(32768);
  const auto baseline = budget->report().used;
  auto pool = timeline::GraphContextPool::create(budget, registered_graph_owner(), 1);
  auto token = pool->try_reserve({1, 4, 1});
  ASSERT_TRUE(token);
  pool->submit(*token);
  pool->mark_uncertain(*token);
  pool->mark_uncertain(*token);
  const auto retained = budget->report().used;
  EXPECT_FALSE(pool->retire(*token, false));
  EXPECT_EQ(pool->report().uncertain, 1U);
  EXPECT_TRUE(pool->report().stopped);
  EXPECT_FALSE(pool->try_reserve({2, 4, 1}));
  auto weak = std::weak_ptr{pool};
  pool.reset();
  EXPECT_FALSE(weak.expired());
  EXPECT_EQ(budget->report().used, retained);
  pool = weak.lock();
  ASSERT_NE(pool, nullptr);
  EXPECT_THROW(pool->cancel(*token), timeline::CollectionError);
  EXPECT_TRUE(pool->retire(*token, true));
  token.reset();
  pool.reset();
  // Weak control-block ownership remains charged by the shared budget allocator.
  weak.reset();
  EXPECT_EQ(budget->report().used, baseline);
}

TEST(TimelineGraphContextTest, CompletionAllowsFreshReplayWhilePreviousDescriptionStaysAValue) {
  const auto pool =
      timeline::GraphContextPool::create(timeline::MemoryBudget::create(32768), registered_graph_owner(), 1);
  const auto first = pool->try_reserve({1, 4, 1});
  ASSERT_TRUE(first);
  const auto evidence = pool->description(*first);
  pool->submit(*first);
  EXPECT_TRUE(pool->retire(*first, true));
  const auto next = pool->try_reserve({2, 4, 1});
  ASSERT_TRUE(next);
  EXPECT_GT(next->generation(), first->generation());
  EXPECT_EQ(evidence.execution_sequence, 1U);
  EXPECT_EQ(pool->description(*next).execution_sequence, 2U);
  EXPECT_THROW(pool->retire(*first, true), timeline::CollectionError);
  pool->cancel(*next);
}

TEST(TimelineGraphContextTest, CaptureHasNoExecutionAndEagerHasNoTemplate) {
  const auto pool =
      timeline::GraphContextPool::create(timeline::MemoryBudget::create(32768), registered_graph_owner(), 2);
  const auto capture = pool->try_reserve({0, 4, 1});
  const auto eager = pool->try_reserve({1, 0, 2});
  ASSERT_TRUE(capture);
  ASSERT_TRUE(eager);
  EXPECT_EQ(pool->description(*capture).execution_sequence, 0U);
  EXPECT_EQ(pool->description(*eager).template_sequence, 0U);
  pool->cancel(*capture);
  pool->cancel(*eager);
  const auto activity = pool->try_reserve({(std::uint64_t{1} << 63) + 1, 4, 2});
  ASSERT_TRUE(activity);
  pool->cancel(*activity);
  EXPECT_THROW(pool->try_reserve({0, 0, 1}), timeline::CollectionError);
  EXPECT_THROW(pool->try_reserve({1, 4, 0}), timeline::CollectionError);
  EXPECT_THROW(pool->try_reserve({std::uint64_t{1} << 63, 4, 1}), timeline::CollectionError);
}

TEST(TimelineGraphContextTest, RegistrationAndSharedBudgetRejectBeforeStorageIsPublished) {
  const auto budget = timeline::MemoryBudget::create(32768);
  const auto before = budget->report().used;
  auto owner = registered_graph_owner();
  owner.process.runtime_role = xpool::RuntimeRole::AtnAgent;
  EXPECT_THROW(timeline::GraphContextPool::create(budget, owner, 1), timeline::CollectionError);
  owner.process.runtime_role = xpool::RuntimeRole::Daemon;
  EXPECT_THROW(timeline::GraphContextPool::create(budget, owner, 1), timeline::CollectionError);
  owner = registered_graph_owner();
  owner.host.producer = 0;
  EXPECT_THROW(timeline::GraphContextPool::create(budget, owner, 1), timeline::CollectionError);
  EXPECT_THROW(timeline::GraphContextPool::create(budget, registered_graph_owner(), 0), timeline::CollectionError);
  EXPECT_THROW(timeline::GraphContextPool::create(nullptr, registered_graph_owner(), 1), timeline::CollectionError);
  EXPECT_EQ(budget->report().used, before);
  auto held = budget->reserve(timeline::MemoryKind::Metadata, budget->report().limit - before);
  EXPECT_THROW(timeline::GraphContextPool::create(budget, registered_graph_owner(), 1), timeline::CollectionError);
  EXPECT_EQ(budget->report().used, budget->report().limit);
  held.reset();
  EXPECT_EQ(budget->report().used, before);
}

TEST(TimelineGraphContextTest, SlotAllocationFailureReturnsOnlyItsOwnCharges) {
  const auto budget = timeline::MemoryBudget::create(32768);
  const auto before = budget->report().used;
  EXPECT_THROW(timeline::GraphContextPool::create(budget, registered_graph_owner(), 32768), timeline::CollectionError);
  EXPECT_EQ(budget->report().used, before);
  const auto pool = timeline::GraphContextPool::create(budget, registered_graph_owner(), 2);
  EXPECT_GE(budget->report().used - before, timeline::GraphContextPool::host_slot_bytes(2));
}

TEST(TimelineGraphContextTest, RetiredTokenKeepsStorageChargedUntilItsLastCopyIsDropped) {
  const auto budget = timeline::MemoryBudget::create(32768);
  const auto baseline = budget->report().used;
  auto pool = timeline::GraphContextPool::create(budget, registered_graph_owner(), 1);
  auto token = pool->try_reserve({1, 4, 1});
  ASSERT_TRUE(token);
  auto retained_copy = token;
  pool->cancel(*token);
  const auto retained = budget->report().used;
  pool.reset();
  token.reset();
  EXPECT_GT(retained, baseline);
  EXPECT_EQ(budget->report().used, retained);
  retained_copy.reset();
  EXPECT_EQ(budget->report().used, baseline);
}

TEST(TimelineGraphContextTest, ArraySizingIncludesAlignmentAndRejectsOverflowWithoutAllocation) {
  const auto alignment = xpool::arena::kAllocationAlignment;
  for (const auto capacity : {std::size_t{1}, std::size_t{64}, std::size_t{65}}) {
    const auto bytes = timeline::GraphContextWord::array_bytes(capacity);
    EXPECT_EQ(bytes % alignment, 0U);
    EXPECT_GE(bytes, capacity * sizeof(timeline::GraphContextWord));
    EXPECT_LT(bytes - capacity * sizeof(timeline::GraphContextWord), alignment);
  }
  EXPECT_THROW(timeline::GraphContextWord::array_bytes(0), timeline::CollectionError);
  EXPECT_THROW(timeline::GraphContextWord::array_bytes(std::numeric_limits<std::size_t>::max()),
               timeline::CollectionError);
  EXPECT_THROW(timeline::GraphContextPool::host_slot_bytes(std::numeric_limits<std::size_t>::max()),
               timeline::CollectionError);
}

TEST(TimelineGraphContextTest, SlotGenerationNeverWrapsToAValidOldToken) {
  auto slot = timeline::GraphContextWord{.slot_generation = std::numeric_limits<std::uint64_t>::max() - 1};
  EXPECT_EQ(slot.next_generation(), std::numeric_limits<std::uint64_t>::max());
  slot.slot_generation = slot.next_generation();
  EXPECT_EQ(slot.next_generation(), 0U);
  EXPECT_EQ(slot.next_generation(), 0U);
}
