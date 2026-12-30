/**
 * @file network_simplex_test.cpp
 * @brief Parameterized end-to-end correctness tests for the fastestOT solver.
 *
 * Test structure
 * ──────────────
 * Each test case is described by a TestVariant {n, m, numDims, metric, isLazy}.
 * Two test suites are registered:
 *
 *   QuickTests  — Small problem sizes
 *                 Fast enough for agent regression loops.
 *                 Includes both lazy and eager variants through 10K x 10K.
 *
 *   LargeTests  — Larger instances for benchmarking
 *                 Not registered unless FASTEST_OT_ENABLE_LARGE_TESTS=ON.
 *                 When enabled, select with --gtest_filter=LargeTests*.
 *
 * Prerequisites
 * ─────────────
 * Existing expected_*.bin reference files must be present in data/.
 * Use the generate_test_data build target to create missing references.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <iostream>
#include <utility>
#include <vector>

#include "fastest_ot/solver_runner.h"
#include "fastest_ot/spanning_tree.h"
#include "fastest_ot/thread_pool.h"
#include "test_utils.h"

// ============================================================================
// Fixture
// ============================================================================

class NetworkSimplexTest
    : public ::testing::TestWithParam<TestVariant> {
 protected:
  static constexpr double kRelTol = 1e-6;
  static constexpr double kAbsTol = 1e-9;
};

// ============================================================================
// Test body
// ============================================================================

TEST_P(NetworkSimplexTest, OptimalCostCorrect) {
  const TestVariant p = GetParam();

  std::cout << "Testing " << p.name() << '\n';

  // Load coordinate instance (auto-creates data files if missing).
  const CoordProblemInstance inst =
      load_coord_instance(p.n, p.m, p.numDims);

  // Load expected cost (throws with a helpful message if not generated yet).
  const double expected = load_expected_cost(p.n, p.m, p.numDims, p.metric);

  double actual = 0.0;
  if (p.isLazy) {
    actual = fastest_ot::solve_ot_fastest_lazy(
        inst.sources, inst.targets, inst.source_coords, inst.target_coords,
        static_cast<size_t>(p.numDims), p.metric);
  } else {
    // Eager: compute the cost matrix inline — never read from or written to
    // disk.  Uses the same kernel arithmetic as the lazy path.
    auto costs =
        compute_cost_matrix(inst.source_coords.data(),
                            inst.target_coords.data(), p.n, p.m,
                            static_cast<size_t>(p.numDims), p.metric);
    actual = fastest_ot::solve_ot_fastest(inst.sources, inst.targets, costs);
  }

  ASSERT_TRUE(approximately_equal(expected, actual, kRelTol, kAbsTol))
      << "Cost mismatch for " << p.name() << '\n'
      << describe_comparison(expected, actual, kRelTol, kAbsTol);
}

// ============================================================================
// Test name generator
// ============================================================================

static std::string TestParamName(
    const ::testing::TestParamInfo<TestVariant>& info) {
  return info.param.name();
}

TEST(PotentialRangesTest, DynamicRangesCoverPotentialIntervalOnce) {
  using Tree = SpanningTree<uint32_t, uint64_t>;
  using NodeRange = Tree::SubtreeRange;
  Tree tree;
  tree.initializeStar(3, 4, [](uint32_t) { return true; });
  tree.exchangeEdge({4, 0, tree.root(), 4}, 0);

  constexpr uint64_t rangeCount = 3;
  fastest_ot::CostThreadPool pool(2);
  std::vector<double> potentials(8, 1.0);
  uint64_t rangesPublished = 0;

  pool.dispatchDynamic<NodeRange>(
      1,
      [&](auto publish) {
        tree.traverseRanges(
            tree.root(), tree.subtreeSize(tree.root()), 3, 0, [&](const NodeRange& range) {
              publish(range);
              ++rangesPublished;
            });
      },
      [&](const NodeRange& range) {
        tree.traverseSubtree(range.begin, range.end, [&](const auto& node) {
          potentials[node.id] += 2.0;
        });
      });

  EXPECT_EQ(rangesPublished, rangeCount);
  for (uint32_t node = 0; node < 8; ++node) EXPECT_EQ(potentials[node], 3.0);
}

TEST(PotentialRangesTest, FlexibleRangesRespectCircularInterval) {
  SpanningTree<uint32_t, uint64_t> tree;
  tree.initializeStar(5, 6, [](uint32_t) { return true; });
  tree.exchangeEdge({5, 0, tree.root(), 5}, 0);
  tree.exchangeEdge({6, 0, tree.root(), 6}, 0);

  std::vector<uint32_t> order;
  tree.traverseSubtree(tree.root(), [&](auto node) { order.push_back(node.id); });
  for (size_t start = 0; start < order.size(); ++start) {
    for (size_t length = 1; length <= order.size(); ++length) {
      size_t visited = 0;
      tree.traverseRanges(order[start], length, 4, 1, [&](auto range) {
        size_t count = 0;
        tree.traverseSubtree(range.begin, range.end, [&](auto node) {
          EXPECT_EQ(node.id, order[(start + visited) % order.size()]);
          ++visited;
          ++count;
        });
        EXPECT_GT(count, 0);
        EXPECT_LE(count, 5);
        if (visited < length) EXPECT_GE(count, 3);
      });
      EXPECT_EQ(visited, length);
    }
  }
}

TEST(CallbackKernelTest, SliceOnlySupportsScalarAndBatchedFallback) {
  struct Calls {
    uint64_t singletons{0};
    uint64_t batches{0};
    uint64_t largestBatch{0};
  } calls;
  auto slice = [](uint64_t row, uint64_t begin, uint64_t count, double* out,
                  void* context) {
    auto& calls = *static_cast<Calls*>(context);
    calls.singletons += count == 1;
    calls.batches += count > 1;
    calls.largestBatch = std::max(calls.largestBatch, count);
    for (uint64_t k = 0; k < count; ++k) out[k] = 100.0 * row + begin + k;
  };
  fastest_ot::CallbackKernel kernel(slice, nullptr, nullptr, &calls);
  EXPECT_DOUBLE_EQ(kernel.computeArc(3, 5), 305.0);
  EXPECT_EQ(calls.singletons, 1);
  EXPECT_DOUBLE_EQ(kernel.maxPossibleCost(3, 2050), 2249.0);
  EXPECT_GT(calls.batches, 0);
  EXPECT_LE(calls.largestBatch, 1024);

  fastest_ot::CallbackKernel bounded(slice, &calls, 3000.0);
  const auto priorBatches = calls.batches;
  EXPECT_DOUBLE_EQ(bounded.maxPossibleCost(3, 2050), 3000.0);
  EXPECT_EQ(calls.batches, priorBatches);  // A supplied bound avoids a full scan.
  EXPECT_DOUBLE_EQ(bounded.computeArc(3, 5), 305.0);
  EXPECT_THROW((fastest_ot::CallbackKernel(nullptr, &calls, 1.0)),
               std::invalid_argument);
  EXPECT_THROW((fastest_ot::CallbackKernel(slice, &calls, -1.0)),
               std::invalid_argument);
}

// ============================================================================
// QuickTests
// ============================================================================
//
// Size           Arc count   Eager?
// 1000 × 5000       5 M      yes
// 5000 × 5000      25 M      yes
// 5000 × 10000     50 M      yes
// 10000 × 10000   100 M      yes

INSTANTIATE_TEST_SUITE_P(
    QuickTests, NetworkSimplexTest,
    ::testing::ValuesIn(build_variants(kQuickTestSizes)),
    TestParamName);

// ============================================================================
// LargeTests
// ============================================================================
//
// Registered with CTest when FASTEST_OT_ENABLE_LARGE_TESTS is enabled.
// Variants need saved inputs and a reference objective for each selected size.

#ifdef FASTEST_OT_ENABLE_LARGE_TESTS
INSTANTIATE_TEST_SUITE_P(
    LargeTests, NetworkSimplexTest,
    ::testing::ValuesIn(build_variants(kLargeTestSizes)),
    TestParamName);
#endif

// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
