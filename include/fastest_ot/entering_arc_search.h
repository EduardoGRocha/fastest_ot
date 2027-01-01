#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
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
  static constexpr Cost REDUCED_COST_EPSILON = 2.2204460492503131e-15;

 public:
  // For a sparse row firstArc is the dense row base and count is its stored
  // degree. The CSR columns map compact SIMD offsets back to target indices.
  struct Block {
    uint64_t blockIndex;
    ArcsType firstArc;
    ArcsType count;
    BlockCoordinate sourceIndex;
    BlockCoordinate firstTargetIndex;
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
        explicitColumns_(costs.hasExplicitColumns()),
        pool_(pool),
        results_(pool_.numThreads()) {
    if (explicitColumns_) {
      for (BlockCoordinate row = 0; row < numRows_; ++row) {
        if (!costs_.rowColumns(row).empty()) sparseRows_.push_back(row);
      }
      // POT's block search counts stored arcs, including basic arcs. Finish
      // the current row so a single SIMD scan never crosses source nodes.
      // When pricing in parallel, target a ~4x wider combined window split
      // across workers so each pivot evaluates more candidates without
      // stalling.
      const uint64_t singleBudget = std::max<uint64_t>(
          10, static_cast<uint64_t>(
                  std::sqrt(static_cast<double>(costs_.storedCount()))));
      sparseBudget_ =
          pool_.numThreads() > 1
              ? std::max<uint64_t>(10, (4 * singleBudget) / pool_.numThreads())
              : singleBudget;
      blockCount_ = sparseRows_.size();
      if (blockCount_ > 0) {
        const uint64_t avgRow =
            std::max<uint64_t>(1, costs_.storedCount() / blockCount_);
        sparseChunkRows_ =
            std::clamp<uint64_t>((sparseBudget_ + avgRow - 1) / avgRow, 1, 64);
      }
    }
  }

  [[nodiscard]] uint64_t blockCount() const noexcept { return blockCount_; }
  [[nodiscard]] uint64_t nextBlock() const noexcept {
    if (explicitColumns_) return sparseCursor_;
    return blockCount_
               ? nextBlock_.load(std::memory_order_relaxed) % blockCount_
               : 0;
  }

  [[nodiscard]] Block describeBlock(uint64_t blockIndex) const {
    if (!blockCount_) throw std::out_of_range("no pricing blocks");
    blockIndex %= blockCount_;
    if (explicitColumns_) {
      const auto row = sparseRows_[blockIndex];
      const auto columns = costs_.rowColumns(row);
      return {blockIndex,
              static_cast<ArcsType>(row) * numColumns_,
              static_cast<ArcsType>(columns.size()),
              row,
              0,
              columns};
    }
    const uint64_t sourceIndex = blockIndex / blocksPerRow_;
    const uint64_t firstTargetIndex = (blockIndex % blocksPerRow_) * blockSize_;
    return {blockIndex,
            static_cast<ArcsType>(sourceIndex * numColumns_ + firstTargetIndex),
            static_cast<ArcsType>(
                std::min<uint64_t>(blockSize_, numColumns_ - firstTargetIndex)),
            static_cast<BlockCoordinate>(sourceIndex),
            static_cast<BlockCoordinate>(firstTargetIndex)};
  }

  // Raw-cost preparation is independent of potentials and tree membership.
  void prepareCosts(const Block& block, ScanScratch& scratch) const {
    if (costs_.needsScratch() && scratch.buffer.size() < block.count) {
      scratch.buffer.resize(block.count);
    }
    scratch.costs = costs_.blockCosts(block.sourceIndex, block.firstTargetIndex,
                                      block.count, scratch.buffer.data());
  }

  // Only call while potentials and membership are stable for this search.
  ScanResult scanPreparedBlock(const Block& block, ScanScratch& scratch) const {
    if (scratch.eligible.size() < block.count) {
      scratch.eligible.resize(block.count, int8_t{1});
    }
    _prepareTreeMask(block, scratch);
    const auto* targets = pi_ + numRows_;
    if (block.columns.empty()) {
      return _scanBlock(block, scratch, targets + block.firstTargetIndex);
    }
    if (scratch.buffer.size() < block.count) scratch.buffer.resize(block.count);
    block.columns.gather(targets, scratch.buffer.data());
    return _scanBlock(block, scratch, scratch.buffer.data());
  }

  std::optional<PricedArc<ArcsType>> findEnteringArc() {
    if (blockCount_ == 0) return std::nullopt;
    if (explicitColumns_) {
      return _findSparseEnteringArc();
    }
    std::atomic<bool> found{false};
    std::atomic<uint64_t> assigned{0};
    const uint32_t jobs = pool_.numThreads();
    pool_.dispatch(jobs, [&](uint64_t job) {
      thread_local ScanScratch scratch;
      ScanResult best;
      while (assigned.fetch_add(1, std::memory_order_relaxed) < blockCount_) {
        auto block =
            describeBlock(nextBlock_.fetch_add(1, std::memory_order_relaxed));
        prepareCosts(block, scratch);
        auto candidate = scanPreparedBlock(block, scratch);
        if (candidate.found) {
          _keepBetter(best, candidate);
          found.store(true, std::memory_order_relaxed);
          break;
        }
        if (found.load(std::memory_order_relaxed)) break;
      }
      results_[job] = best;
    });
    ScanResult best;
    for (const auto& result : results_) _keepBetter(best, result);
    if (best.best_arc == std::numeric_limits<ArcsType>::max())
      return std::nullopt;
    return PricedArc<ArcsType>{best.best_arc, best.position};
  }

  void resetSearch(ArcsType arc) {
    const auto [sourceIndex, targetIndex] =
        detail::denseArcCoordinates(arc, numColumns_);
    if (explicitColumns_) {
      const auto row =
          std::lower_bound(sparseRows_.begin(), sparseRows_.end(), sourceIndex);
      sparseCursor_ = row == sparseRows_.end() ? 0 : row - sparseRows_.begin();
      return;
    }
    nextBlock_.store(sourceIndex * blocksPerRow_ + targetIndex / blockSize_,
                     std::memory_order_relaxed);
  }

 private:
  std::optional<PricedArc<ArcsType>> _findSparseEnteringArc() {
    const uint32_t jobs = pool_.numThreads();
    if (jobs <= 1 || blockCount_ < uint64_t{jobs} * 4) {
      ScanResult best;
      uint64_t priced = 0;
      for (uint64_t i = 0; i < blockCount_; ++i) {
        const auto block = describeBlock(sparseCursor_);
        priced += block.count;
        if (++sparseCursor_ == blockCount_) sparseCursor_ = 0;
        prepareCosts(block, sparseScratch_);
        const auto candidate = scanPreparedBlock(block, sparseScratch_);
        if (candidate.found) _keepBetter(best, candidate);
        if (priced >= sparseBudget_) {
          if (best.found)
            return PricedArc<ArcsType>{best.best_arc, best.position};
          priced = 0;
        }
      }
      // The last partial group still participates in the optimality check.
      if (best.found) return PricedArc<ArcsType>{best.best_arc, best.position};
      return std::nullopt;
    }

    std::atomic<bool> found{false};
    std::atomic<uint64_t> claimed{0};
    const uint64_t startCursor = sparseCursor_;
    const uint64_t chunkRows = sparseChunkRows_;
    pool_.dispatch(jobs, [&](uint64_t job) {
      thread_local ScanScratch scratch;
      ScanResult best;
      uint64_t priced = 0;
      while (!found.load(std::memory_order_relaxed)) {
        const uint64_t begin =
            claimed.fetch_add(chunkRows, std::memory_order_relaxed);
        if (begin >= blockCount_) break;
        const uint64_t end = std::min(begin + chunkRows, blockCount_);
        for (uint64_t idx = begin; idx < end; ++idx) {
          const auto block = describeBlock(startCursor + idx);
          priced += block.count;
          prepareCosts(block, scratch);
          const auto candidate = scanPreparedBlock(block, scratch);
          if (candidate.found) _keepBetter(best, candidate);
          if (found.load(std::memory_order_relaxed)) break;
        }
        if (priced >= sparseBudget_) {
          if (best.found) {
            found.store(true, std::memory_order_relaxed);
            break;
          }
          priced = 0;
        }
      }
      results_[job] = best;
    });
    sparseCursor_ =
        (startCursor +
         std::min(claimed.load(std::memory_order_relaxed), blockCount_)) %
        blockCount_;
    ScanResult best;
    for (const auto& result : results_) _keepBetter(best, result);
    if (best.best_arc == std::numeric_limits<ArcsType>::max()) {
      return std::nullopt;
    }
    return PricedArc<ArcsType>{best.best_arc, best.position};
  }

  static void _keepBetter(ScanResult& best, const ScanResult& candidate) {
    if (candidate.min_cost < best.min_cost ||
        (candidate.min_cost == best.min_cost &&
         candidate.best_arc < best.best_arc)) {
      best = candidate;
    }
  }

  void _prepareTreeMask(const Block& block, ScanScratch& scratch) const {
    for (auto pos : scratch.dirty) scratch.eligible[pos] = 1;
    scratch.dirty.clear();
    if (!arcIndex_) return;
    for (auto position : arcIndex_->treePositionsForSource(block.sourceIndex)) {
      const auto lane = position - block.firstTargetIndex;
      if (lane >= block.count) continue;
      scratch.eligible[lane] = 0;
      scratch.dirty.push_back(lane);
    }
  }

  static ArcsType _blockSizeFor(ArcsType arcCount, uint32_t pricingLanes) {
    constexpr double blocksPerLane = 2.0;
    constexpr ArcsType minimum = 128;
    auto count = std::max(ArcsType(std::sqrt(static_cast<double>(arcCount)) /
                                   (blocksPerLane * pricingLanes)),
                          minimum);
    constexpr size_t alignment =
        std::lcm(size_t{32}, size_t{64} / sizeof(ArcsType));
    return ((count + alignment - 1) / alignment) * alignment;
  }

  const NodesType numRows_;
  const NodesType numColumns_;
  const ArcsType blockSize_;
  const uint64_t blocksPerRow_;
  uint64_t blockCount_;
  std::vector<BlockCoordinate> sparseRows_;
  uint64_t sparseBudget_ = 0;
  uint64_t sparseChunkRows_ = 1;
  ScanScratch sparseScratch_;
  uint64_t sparseCursor_ = 0;
  const Cost* pi_;
  const TreeArcIndex<ArcsType>* arcIndex_;
  const CostKernel& costs_;
  const bool explicitColumns_;
  CostThreadPool& pool_;
  std::atomic<uint64_t> nextBlock_{};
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
            reduced < -REDUCED_COST_EPSILON * scale,
            block.firstTargetIndex + lane};
  }
};

}  // namespace fastest_ot
