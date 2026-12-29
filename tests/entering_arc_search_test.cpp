#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "fastest_ot/entering_arc_search.h"
#include "indexed_costs.h"

namespace fastest_ot {
namespace {

TEST(EnteringArcSearchTest, PreparedCostsUseCurrentPotentialsAndMembership) {
  // Given a pricing block with prepared costs
  auto costs = CostProvider::FromKernel(std::make_shared<IndexedCosts>(), 1, 3);
  TreeArcIndex<uint32_t> index(1, 3, 3, 4);
  double potentials[] = {0, 0, 0, 0};
  using Search = ParallelEnteringArcSearch<uint16_t, uint32_t, double>;
  CostThreadPool pool(1);
  Search search(1, 3, 3, potentials, costs, &index, pool);
  Search::ScanScratch scratch;
  auto block = search.describeBlock(0);
  search.prepareCosts(block, scratch);

  // When a pivot changes both potentials and tree membership before scanning
  potentials[1] = potentials[2] = potentials[3] = 10;
  index.insertTreeArc(0);
  const auto firstScan = search.scanPreparedBlock(block, scratch);

  // Then the scan uses the new potentials and skips the tree arc
  EXPECT_EQ(firstScan.best_arc, 1);

  // When arc 0 leaves the tree and the block is scanned again
  index.eraseTreeArc(0);
  const auto secondScan = search.scanPreparedBlock(block, scratch);

  // Then arc 0 is eligible and wins
  EXPECT_EQ(secondScan.best_arc, 0);
}

TEST(EnteringArcSearchTest, BlockSizeScalesWithPricingLanes) {
  constexpr uint32_t rows = 8192;
  constexpr uint32_t columns = 8192;
  const auto costs = CostProvider::FromKernel(std::make_shared<IndexedCosts>(),
                                              rows, columns);
  const std::vector<double> potentials(rows + columns);
  for (const auto& [lanes, expected] :
       {std::pair{8u, 512u}, std::pair{16u, 256u}, std::pair{32u, 128u}}) {
    CostThreadPool pool(lanes);
    ParallelEnteringArcSearch<uint32_t, uint64_t, double> search(
        rows, columns, uint64_t{rows} * columns, potentials.data(), costs,
        nullptr, pool);
    EXPECT_EQ(search.describeBlock(0).count, expected);
  }
}

TEST(EnteringArcSearchTest, BlocksCoverRowsIncludingPartialTails) {
  // Given two rows that each end in a partial block
  std::vector<double> values(2 * 130, 1);
  auto costs = CostProvider::FromMatrix(values.data(), 2, 130);
  std::vector<double> potentials(132);
  CostThreadPool pool(1);
  ParallelEnteringArcSearch<uint16_t, uint32_t, double> search(
      2, 130, 260, potentials.data(), costs, nullptr, pool);

  // When enumerating the search blocks
  const auto blockCount = search.blockCount();

  // Then the blocks cover the matrix in order and never cross a row boundary
  EXPECT_EQ(blockCount, 4);
  uint32_t next = 0;
  for (uint64_t i = 0; i < blockCount; ++i) {
    auto block = search.describeBlock(i);
    EXPECT_EQ(block.firstArc, next);
    EXPECT_EQ(block.sourceIndex * 130 + block.firstTargetIndex,
              block.firstArc);
    EXPECT_EQ(block.firstArc / 130, (block.firstArc + block.count - 1) / 130);
    next += block.count;
  }
  EXPECT_EQ(next, 260);
}

TEST(EnteringArcSearchTest, IgnoresNegativeReducedCostWithinTolerance) {
  // The target potential exceeds the cost by one representable step.
  const double matrix[] = {1.0};
  auto costs = CostProvider::FromMatrix(matrix, 1, 1);
  const double potentials[] = {0.0, std::nextafter(1.0, 2.0)};
  CostThreadPool pool(1);
  ParallelEnteringArcSearch<uint16_t, uint32_t, double> search(
      1, 1, 1, potentials, costs, nullptr, pool);

  const auto enteringArc = search.findEnteringArc();

  EXPECT_FALSE(enteringArc.has_value());
}

TEST(EnteringArcSearchTest, ReusedResultsDoNotLeakCandidatesIntoLaterSearches) {
  // Given a search that already found an entering arc
  const double matrix[] = {0, 1, 2};
  auto costs = CostProvider::FromMatrix(matrix, 1, 3);
  double potentials[] = {0, 10, 10, 10};
  CostThreadPool pool(2);
  ParallelEnteringArcSearch<uint16_t, uint32_t, double> search(
      1, 3, 3, potentials, costs, nullptr, pool);
  ASSERT_EQ(search.findEnteringArc(), 0);

  // When searching again with no negative reduced costs
  potentials[1] = potentials[2] = potentials[3] = 0;
  const auto enteringArc = search.findEnteringArc();

  // Then the search returns no candidate
  EXPECT_FALSE(enteringArc.has_value());
}

}  // namespace
}  // namespace fastest_ot
