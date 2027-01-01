#include "fastest_ot/entering_arc_search.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "fastest_ot/sparse_costs.h"
#include "indexed_costs.h"

namespace fastest_ot {
namespace {

TEST(EnteringArcSearchTest, PreparedCostsUseCurrentPotentialsAndMembership) {
  // Given a pricing block with prepared costs
  IndexedCosts costs;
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

TEST(EnteringArcSearchTest, SparseBlocksSkipHolesAndRefreshTreeMembership) {
  // Stored entries far apart in column space are adjacent in the SIMD scan.
  const std::vector<int64_t> offsets{0, 2, 2, 3};
  const std::vector<int64_t> columns{0, 97, 300};
  const std::vector<double> values{0, 1, 2};
  auto kernel =
      std::make_shared<SparseCostKernel>(3, 301, offsets, columns, values);

  TreeArcIndex<uint32_t> index(3, 903, 301, 304, kernel.get());
  std::vector<double> potentials(304, 10);
  potentials[0] = potentials[1] = potentials[2] = 0;
  CostThreadPool pool(1);
  using Search = ParallelEnteringArcSearch<uint16_t, uint32_t, double>;
  Search search(3, 301, 903, potentials.data(), *kernel, &index, pool);
  ASSERT_EQ(search.blockCount(), 2);
  EXPECT_EQ(search.describeBlock(0).count, 2);
  EXPECT_EQ(search.describeBlock(1).count, 1);
  Search::ScanScratch scratch;
  const auto first = search.describeBlock(0);
  search.prepareCosts(first, scratch);

  index.insertTreeArc(0, 0);
  EXPECT_EQ(search.scanPreparedBlock(first, scratch).best_arc, 97);
  EXPECT_EQ(search.scanPreparedBlock(first, scratch).position, 1);
  index.eraseTreeArc(0);
  EXPECT_EQ(search.scanPreparedBlock(first, scratch).best_arc, 0);

  // A changed target potential must be gathered again without preparing costs.
  potentials[3 + 97] = 15;
  EXPECT_EQ(search.scanPreparedBlock(first, scratch).best_arc, 97);
  const auto winner = search.scanPreparedBlock(first, scratch);
  index.insertTreeArc(winner.best_arc, winner.position);
  EXPECT_EQ(search.scanPreparedBlock(first, scratch).best_arc, 0);
  index.eraseTreeArc(97);
  potentials[3 + 97] = 10;

  // The compact mask is reused even though the next target is column 300.
  const auto last = search.describeBlock(1);
  search.prepareCosts(last, scratch);
  EXPECT_EQ(search.scanPreparedBlock(last, scratch).best_arc, 902);
  index.insertTreeArc(902, 0);
  EXPECT_FALSE(search.scanPreparedBlock(last, scratch).found);
  search.resetSearch(902);
  EXPECT_EQ(search.nextBlock(), 1);
  EXPECT_EQ(search.findEnteringArc().value().id, 0);
}

TEST(EnteringArcSearchTest, SparsePricingCountsStoredArcsAcrossRows) {
  // The square root of 129 rounds down to 11. Each row contributes
  // one stored cost, independent of the number of missing columns.
  constexpr uint32_t rows = 129;
  constexpr uint32_t cols = 100000;
  std::vector<int64_t> offsets(rows + 1);
  std::iota(offsets.begin(), offsets.end(), 0);
  const std::vector<int64_t> columns(rows, cols - 1);
  std::vector<double> values(rows, 10);
  values[0] = 9;
  values[10] = 3;
  values[11] = 1;
  auto kernel =
      std::make_shared<SparseCostKernel>(rows, cols, offsets, columns, values);

  std::vector<double> potentials(rows + cols);
  potentials.back() = 10;
  CostThreadPool pool(1);
  ParallelEnteringArcSearch<uint32_t, uint32_t, double> search(
      rows, cols, rows * cols, potentials.data(), *kernel, nullptr, pool);

  // The first improving arc loses to a better one in the same pricing group.
  EXPECT_EQ(search.findEnteringArc().value().id, 11 * cols - 1);
  EXPECT_EQ(search.nextBlock(), 11);
  EXPECT_EQ(search.findEnteringArc().value().id, 12 * cols - 1);

  // A full cycle from row 127 ends with a partial group including row 126.
  search.resetSearch(127 * cols + cols - 1);
  potentials[126] = -12;
  potentials[0] = potentials[10] = potentials[11] = 10;
  ASSERT_EQ(search.findEnteringArc().value().id, 127 * cols - 1);
  potentials[126] = 0;
  EXPECT_FALSE(search.findEnteringArc().has_value());
}

TEST(EnteringArcSearchTest,
     ParallelSparseSearchFindsUniqueArcAndStopsAtOptimum) {
  constexpr uint32_t rows = 256;
  constexpr uint32_t cols = 1024;
  std::vector<int64_t> offsets(rows + 1);
  std::iota(offsets.begin(), offsets.end(), 0);
  const std::vector<int64_t> columns(rows, cols - 1);
  std::vector<double> values(rows, 10);
  values[200] = 1;
  auto kernel =
      std::make_shared<SparseCostKernel>(rows, cols, offsets, columns, values);

  TreeArcIndex<uint32_t> index(rows, rows * cols, cols, rows + cols,
                               kernel.get());
  std::vector<double> potentials(rows + cols, 0);
  potentials.back() = 5;
  CostThreadPool pool(4);
  ParallelEnteringArcSearch<uint32_t, uint32_t, double> search(
      rows, cols, rows * cols, potentials.data(), *kernel, &index, pool);

  // Only row 200 has a negative reduced cost (1 + 0 - 5 = -4).
  ASSERT_EQ(search.findEnteringArc().value().id, 200 * cols + cols - 1);

  // After that arc enters the basis, no eligible improving arc remains.
  index.insertTreeArc(200 * cols + cols - 1, 0);
  EXPECT_FALSE(search.findEnteringArc().has_value());
}

TEST(EnteringArcSearchTest, SplitRowUsesStoredOffsetsForMasksWinnersAndReset) {
  // Given a row with widely spaced target IDs, a short tail and empty neighbors
  constexpr uint32_t rows = 3;
  constexpr uint32_t cols = 1024;
  constexpr size_t degree = 259;
  const std::vector<int64_t> offsets{0, 0, degree, degree};
  std::vector<int64_t> columns(degree);
  for (size_t pos = 0; pos < degree; ++pos) columns[pos] = 3 * pos + 1;
  std::vector<double> values(degree, 20);
  values[127] = values[128] = values[256] = 0;
  values[129] = 2;
  values[258] = 3;
  SparseCostKernel costs(rows, cols, offsets, columns, values);
  TreeArcIndex<uint32_t> index(rows, rows * cols, cols, rows + cols, &costs);
  const auto arc = [&](uint32_t pos) {
    return static_cast<uint32_t>(cols + columns[pos]);
  };
  for (auto pos : {127u, 128u, 256u}) index.insertTreeArc(arc(pos), pos);
  std::vector<double> potentials(rows + cols, 0);
  potentials[rows + columns[127]] = 10;
  potentials[rows + columns[128]] = 10;
  potentials[rows + columns[129]] = 5;
  potentials[rows + columns[256]] = 10;
  potentials[rows + columns[258]] = 5;

  // When pricing partitions the stored entries into row-local blocks
  CostThreadPool pool(1);
  using Search = ParallelEnteringArcSearch<uint16_t, uint32_t, double>;
  Search search(rows, cols, rows * cols, potentials.data(), costs, &index,
                pool);
  ASSERT_EQ(search.blockCount(), 3);
  EXPECT_EQ(search.describeBlock(0).count, 128);
  const auto middle = search.describeBlock(1);
  EXPECT_EQ(middle.rowOffset, 128);
  EXPECT_EQ(middle.columns[1], columns[129]);
  EXPECT_EQ(search.describeBlock(2).count, 3);
  search.resetSearch(0);
  EXPECT_EQ(search.nextBlock(), 0);
  search.resetSearch(arc(258));
  EXPECT_EQ(search.nextBlock(), 2);

  // Then reset lands on the correct block and a mask cannot leak into its tail.
  search.resetSearch(arc(129));
  EXPECT_EQ(search.nextBlock(), 1);
  const auto first = search.findEnteringArc();
  ASSERT_TRUE(first);
  EXPECT_EQ(first->id, arc(129));
  EXPECT_EQ(first->position, 129);
  EXPECT_EQ(search.nextBlock(), 2);
  index.insertTreeArc(first->id, first->position);
  const auto tail = search.findEnteringArc();
  ASSERT_TRUE(tail);
  EXPECT_EQ(tail->id, arc(258));
  EXPECT_EQ(tail->position, 258);
  // Three tail entries do not meet the budget. The scan wraps and finishes
  // block 0 before accepting the winner, leaving block 1 for the next search.
  EXPECT_EQ(search.nextBlock(), 1);
  index.insertTreeArc(tail->id, tail->position);
  EXPECT_FALSE(search.findEnteringArc());
  index.eraseTreeArc(arc(128));
  EXPECT_EQ(search.findEnteringArc().value().position, 128);
}

TEST(EnteringArcSearchTest, ParallelWorkersCanPricePartsOfOneSparseRow) {
  // Given a single long row with only one improving route
  constexpr uint32_t degree = 4099;
  constexpr uint32_t cols = 2 * degree;
  const std::vector<int64_t> offsets{0, degree};
  std::vector<int64_t> columns(degree);
  for (uint32_t pos = 0; pos < degree; ++pos) columns[pos] = 2 * pos;
  const std::vector<double> values(degree, 1);
  SparseCostKernel costs(1, cols, offsets, columns, values);
  std::vector<double> potentials(1 + cols);
  potentials[1 + columns.back()] = 3;
  CostThreadPool pool(4);
  ParallelEnteringArcSearch<uint32_t, uint64_t, double> search(
      1, cols, cols, potentials.data(), costs, nullptr, pool);

  // When the winner lies in the last partial block
  ASSERT_GT(search.blockCount(), pool.numThreads());
  const auto winner = search.findEnteringArc();

  // Then its ID and position agree, and a full pass finds no stale candidate
  ASSERT_TRUE(winner);
  EXPECT_EQ(winner->id, columns.back());
  EXPECT_EQ(winner->position, degree - 1);
  potentials[1 + columns.back()] = 0;
  const auto cursor = search.nextBlock();
  EXPECT_FALSE(search.findEnteringArc());
  EXPECT_EQ(search.nextBlock(), cursor);
}

TEST(EnteringArcSearchTest, DenseShortTailChecksBudgetBeforeNextRow) {
  // Given two improving routes on opposite sides of a row boundary
  std::vector<double> values(2 * 130, 10);
  values[129] = 3;
  values[130] = 1;
  DenseCost costs(values.data(), 2, 130);
  std::vector<double> potentials(132, 5);
  potentials[0] = potentials[1] = 0;
  CostThreadPool pool(1);
  ParallelEnteringArcSearch<uint16_t, uint32_t, double> search(
      2, 130, 260, potentials.data(), costs, nullptr, pool);

  // When starting in the two-entry tail of the first row
  search.resetSearch(129);

  // Then a budget of one arc stops after the first complete block
  EXPECT_EQ(search.findEnteringArc().value().id, 129);
  EXPECT_EQ(search.nextBlock(), 2);
  EXPECT_EQ(search.findEnteringArc().value().id, 130);
}

TEST(EnteringArcSearchTest, BlockSizeScalesWithPricingLanes) {
  constexpr uint32_t rows = 8192;
  constexpr uint32_t columns = 8192;
  const IndexedCosts costs;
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
  auto costs = DenseCost(values.data(), 2, 130);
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
    EXPECT_EQ(block.sourceIndex * 130 + block.rowOffset, block.firstArc);
    EXPECT_EQ(block.firstArc / 130, (block.firstArc + block.count - 1) / 130);
    next += block.count;
  }
  EXPECT_EQ(next, 260);
}

TEST(EnteringArcSearchTest, IgnoresNegativeReducedCostWithinTolerance) {
  // The target potential exceeds the cost by one representable step.
  const double matrix[] = {1.0};
  auto costs = DenseCost(matrix, 1, 1);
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
  auto costs = DenseCost(matrix, 1, 3);
  double potentials[] = {0, 10, 10, 10};
  CostThreadPool pool(2);
  ParallelEnteringArcSearch<uint16_t, uint32_t, double> search(
      1, 3, 3, potentials, costs, nullptr, pool);
  ASSERT_EQ(search.findEnteringArc().value().id, 0);

  // When searching again with no negative reduced costs
  potentials[1] = potentials[2] = potentials[3] = 0;
  const auto enteringArc = search.findEnteringArc();

  // Then the search returns no candidate
  EXPECT_FALSE(enteringArc.has_value());
}

}  // namespace
}  // namespace fastest_ot
