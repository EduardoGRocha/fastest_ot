#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "aligned_allocator.h"
#include "costs.h"
#include "dense_bipartite_layout.h"
#include "simd_kernels.h"
#include "thread_pool.h"
#include "tree_arc_index.h"

namespace fastest_ot {

template <typename NodesType, typename ArcsType, typename Cost>
class ParallelEnteringArcSearch {
  // Keep the row and column in one 64-bit pair on the standard index paths.
  using BlockCoordinate = std::common_type_t<NodesType, uint32_t>;
  static constexpr ArcsType MIN_BLOCK_SIZE = 128;
  static constexpr Cost REDUCED_COST_EPSILON = 2.2204460492503131e-15;

 public:
  // rowOffset indexes the row's stored costs. To recover the solver arc ID,
  // add the lane (dense) or columns[lane] (CSR) to firstArc.
  struct Block {
    uint64_t blockIndex;
    ArcsType firstArc;
    ArcsType count;
    BlockCoordinate sourceIndex;
    BlockCoordinate rowOffset;
    CsrIndices columns{};
  };

  struct ScanScratch {
    std::vector<Cost, AlignedAllocator<Cost, 64>> buffer;
    std::vector<int8_t> eligible;
    std::vector<ArcsType> dirty;
    const Cost* costs = nullptr;
  };

  struct alignas(64) ScanResult {
    Cost min_cost = 0;
    ArcsType best_arc = std::numeric_limits<ArcsType>::max();
    bool found = false;
    uint32_t position = 0;
  };

  // The caller owns the pool and keeps it alive for this search.
  ParallelEnteringArcSearch(NodesType numRows, NodesType numColumns,
                            ArcsType realArcCount, const Cost* potentials,
                            const CostKernel& costs,
                            const TreeArcIndex<ArcsType>* treeArcs,
                            CostThreadPool& pool)
      : numRows_(numRows),
        numColumns_(numColumns),
        blockSize_(_blockSizeFor(realArcCount, pool.numThreads())),
        blocksPerRow_((static_cast<uint64_t>(numColumns) + blockSize_ - 1) /
                      blockSize_),
        blockCount_(static_cast<uint64_t>(numRows) * blocksPerRow_),
        pi_(potentials),
        arcIndex_(treeArcs),
        costs_(costs),
        pool_(pool),
        results_(pool_.numThreads()) {
    if (!costs.hasExplicitColumns()) return;

    // Count stored arcs, including basic arcs. Parallel pricing aims for a
    // combined window four times the single-worker budget.
    const auto stored = costs.storedCount();
    const auto jobs = pool_.numThreads();
    const auto single = std::max<uint64_t>(
        10, static_cast<uint64_t>(std::sqrt(static_cast<double>(stored))));
    pricingBudget_ =
        jobs == 1 ? single : std::max<uint64_t>(10, 4 * single / jobs);

    // Keep short rows intact. Split long rows so workers can share a source.
    blockSize_ = std::max<uint64_t>(MIN_BLOCK_SIZE, pricingBudget_);
    for (BlockCoordinate row = 0; row < numRows_; ++row) {
      const auto count = costs.rowColumns(row).size();
      for (uint64_t offset = 0; offset < count; offset += blockSize_) {
        storedBlocks_.push_back({row, static_cast<BlockCoordinate>(offset)});
      }
    }
    blockCount_ = storedBlocks_.size();
    if (!blockCount_) return;
    const auto average = stored / blockCount_;
    const auto batch = (pricingBudget_ + average - 1) / average;
    blocksPerBatch_ = std::clamp<uint64_t>(batch, 1, 64);
  }

  [[nodiscard]] uint64_t blockCount() const noexcept { return blockCount_; }
  [[nodiscard]] uint64_t nextBlock() const noexcept { return nextBlock_; }

  [[nodiscard]] Block describeBlock(uint64_t blockIndex) const {
    if (!blockCount_) throw std::out_of_range("no pricing blocks");
    blockIndex %= blockCount_;
    if (!storedBlocks_.empty()) {
      const auto [row, offset] = storedBlocks_[blockIndex];
      const auto columns = costs_.rowColumns(row);
      const auto count = std::min<size_t>(blockSize_, columns.size() - offset);
      return {blockIndex,
              static_cast<ArcsType>(row) * numColumns_,
              static_cast<ArcsType>(count),
              row,
              offset,
              columns.subspan(offset, count)};
    }
    const uint64_t sourceIndex = blockIndex / blocksPerRow_;
    const uint64_t rowOffset = (blockIndex % blocksPerRow_) * blockSize_;
    return {blockIndex,
            static_cast<ArcsType>(sourceIndex * numColumns_ + rowOffset),
            static_cast<ArcsType>(
                std::min<uint64_t>(blockSize_, numColumns_ - rowOffset)),
            static_cast<BlockCoordinate>(sourceIndex),
            static_cast<BlockCoordinate>(rowOffset)};
  }

  // Raw-cost preparation is independent of potentials and tree membership.
  void prepareCosts(const Block& block, ScanScratch& scratch) const {
    if (costs_.needsScratch() && scratch.buffer.size() < block.count) {
      scratch.buffer.resize(block.count);
    }
    scratch.costs = costs_.blockCosts(block.sourceIndex, block.rowOffset,
                                      block.count, scratch.buffer.data());
  }

  // Only call while potentials and membership are stable for this search.
  ScanResult scanPreparedBlock(const Block& block, ScanScratch& scratch) const {
    _prepareTreeMask(block, scratch);
    const auto* potentials = _gatherPotentials(block, scratch);
    return _scanBlock(block, scratch, potentials);
  }

  std::optional<PricedArc<ArcsType>> findEnteringArc() {
    if (!blockCount_) return std::nullopt;
    std::atomic<bool> found{false};
    std::atomic<uint64_t> claimed{0};
    const auto jobs = std::min<uint64_t>(
        pool_.numThreads(),
        (blockCount_ + blocksPerBatch_ - 1) / blocksPerBatch_);

    const auto price = [&](uint64_t job) {
      thread_local ScanScratch scratch;
      ScanResult best;
      uint64_t priced = 0;
      do {
        const auto begin =
            claimed.fetch_add(blocksPerBatch_, std::memory_order_relaxed);
        if (begin >= blockCount_) break;
        const auto end = std::min(begin + blocksPerBatch_, blockCount_);
        // Finish a reserved batch even if another worker finds a winner.
        // This keeps the cursor at the first unvisited block.
        for (auto i = begin; i < end; ++i) {
          const auto block = describeBlock(nextBlock_ + i);
          prepareCosts(block, scratch);
          const auto candidate = scanPreparedBlock(block, scratch);
          if (candidate.found) _keepBetter(best, candidate);
          priced += block.count;
        }
        if (priced < pricingBudget_) continue;
        if (best.found) {
          found.store(true, std::memory_order_relaxed);
          break;
        }
        priced = 0;
      } while (!found.load(std::memory_order_relaxed));
      results_[job] = best;
    };
    if (jobs == 1) {
      price(0);
    } else {
      pool_.dispatch(jobs, price);
    }

    const auto scanned =
        std::min(claimed.load(std::memory_order_relaxed), blockCount_);
    nextBlock_ = (nextBlock_ + scanned) % blockCount_;
    ScanResult best;
    for (uint64_t job = 0; job < jobs; ++job) _keepBetter(best, results_[job]);
    if (!best.found) return std::nullopt;
    return PricedArc<ArcsType>{best.best_arc, best.position};
  }

  void resetSearch(ArcsType arc) {
    if (!blockCount_) return;
    const auto [row, col] = detail::denseArcCoordinates(arc, numColumns_);
    if (row >= numRows_) {
      nextBlock_ = 0;
      return;
    }
    if (storedBlocks_.empty()) {
      nextBlock_ = (row * blocksPerRow_ + col / blockSize_) % blockCount_;
      return;
    }

    // Resume in the block containing this route, or at the next stored row.
    const auto columns = costs_.rowColumns(row);
    const auto position = columns.lowerBound(col);
    const auto offset = position == columns.size()
                            ? position
                            : position / blockSize_ * blockSize_;
    const StoredBlock key{static_cast<BlockCoordinate>(row),
                          static_cast<BlockCoordinate>(offset)};
    const auto it =
        std::lower_bound(storedBlocks_.begin(), storedBlocks_.end(), key);
    nextBlock_ = it == storedBlocks_.end() ? 0 : it - storedBlocks_.begin();
  }

 private:
  const Cost* _gatherPotentials(const Block& block,
                                ScanScratch& scratch) const {
    const auto* targets = pi_ + numRows_;
    if (block.columns.empty()) return targets + block.rowOffset;

    if (scratch.buffer.size() < block.count) scratch.buffer.resize(block.count);
    block.columns.gather(targets, scratch.buffer.data());
    return scratch.buffer.data();
  }

  static void _keepBetter(ScanResult& best, const ScanResult& candidate) {
    if (candidate.min_cost < best.min_cost ||
        (candidate.min_cost == best.min_cost &&
         candidate.best_arc < best.best_arc)) {
      best = candidate;
    }
  }

  void _prepareTreeMask(const Block& block, ScanScratch& scratch) const {
    if (scratch.eligible.size() < block.count) {
      scratch.eligible.resize(block.count, int8_t{1});
    }
    for (auto pos : scratch.dirty) scratch.eligible[pos] = 1;
    scratch.dirty.clear();
    if (!arcIndex_) return;
    for (auto position : arcIndex_->treePositionsForSource(block.sourceIndex)) {
      const auto lane = position - block.rowOffset;
      if (lane >= block.count) continue;
      scratch.eligible[lane] = 0;
      scratch.dirty.push_back(lane);
    }
  }

  static ArcsType _blockSizeFor(ArcsType arcCount, uint32_t pricingLanes) {
    constexpr double blocksPerLane = 2.0;
    auto count = std::max(ArcsType(std::sqrt(static_cast<double>(arcCount)) /
                                   (blocksPerLane * pricingLanes)),
                          MIN_BLOCK_SIZE);
    constexpr size_t alignment =
        std::lcm(size_t{32}, size_t{64} / sizeof(ArcsType));
    return ((count + alignment - 1) / alignment) * alignment;
  }

  const NodesType numRows_;
  const NodesType numColumns_;
  ArcsType blockSize_;
  const uint64_t blocksPerRow_;
  uint64_t blockCount_;
  using StoredBlock = std::pair<BlockCoordinate, BlockCoordinate>;
  std::vector<StoredBlock> storedBlocks_;
  // Check for a winner after each complete batch once we meet the arc budget.
  uint64_t pricingBudget_ = 1;
  uint64_t blocksPerBatch_ = 1;
  uint64_t nextBlock_ = 0;
  const Cost* pi_;
  const TreeArcIndex<ArcsType>* arcIndex_;
  const CostKernel& costs_;
  CostThreadPool& pool_;
  std::vector<ScanResult> results_;

  ScanResult _scanBlock(const Block& block, const ScanScratch& scratch,
                        const double* targetPotentials) const {
    const auto source = pi_[block.sourceIndex];
    const auto* mask =
        scratch.dirty.empty() ? nullptr : scratch.eligible.data();
    const auto minimum = simd::ScanReducedCosts(scratch.costs, targetPotentials,
                                                source, mask, block.count);
    if (minimum.offset < 0) return {};
    const auto lane = static_cast<uint32_t>(minimum.offset);
    const auto column = block.columns.empty()
                            ? lane
                            : static_cast<uint32_t>(block.columns[lane]);
    const auto arc = static_cast<ArcsType>(block.firstArc + column);
    const auto target = targetPotentials[minimum.offset];
    const auto cost = scratch.costs[minimum.offset];
    const auto reduced = minimum.cost;
    const double scale =
        std::max({std::abs(source), std::abs(target), std::abs(cost)});
    return {static_cast<Cost>(reduced), arc,
            reduced < -REDUCED_COST_EPSILON * scale, block.rowOffset + lane};
  }
};

}  // namespace fastest_ot
