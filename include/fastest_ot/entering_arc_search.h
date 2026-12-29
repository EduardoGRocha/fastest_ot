#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <type_traits>
#include <vector>

#include "aligned_allocator.h"
#include "cost_provider.h"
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
  struct Block {
    uint64_t blockIndex;
    ArcsType firstArc;
    ArcsType count;
    BlockCoordinate sourceIndex;
    BlockCoordinate firstTargetIndex;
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
  };

  // The caller owns the pool and keeps it alive for this search.
  ParallelEnteringArcSearch(NodesType numRows, NodesType numColumns,
                            ArcsType realArcCount, const Cost* potentials,
                            const CostProvider& costs,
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
        results_(pool_.numThreads()) {}

  [[nodiscard]] uint64_t blockCount() const noexcept { return blockCount_; }
  [[nodiscard]] uint64_t nextBlock() const noexcept {
    return nextBlock_.load(std::memory_order_relaxed) % blockCount_;
  }

  [[nodiscard]] Block describeBlock(uint64_t blockIndex) const {
    blockIndex %= blockCount_;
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
    if (costs_.needsScratch() && scratch.buffer.size() < blockSize_) {
      scratch.buffer.resize(blockSize_);
    }
    if (scratch.eligible.size() < blockSize_) {
      scratch.eligible.assign(blockSize_, int8_t{1});
      scratch.dirty.clear();
    }
    scratch.costs = costs_.blockCosts(block.sourceIndex, block.firstTargetIndex,
                                     block.count, scratch.buffer.data());
  }

  // Only call while potentials and membership are stable for this search.
  ScanResult scanPreparedBlock(const Block& block, ScanScratch& scratch) const {
    _prepareTreeMask(block, scratch);
    if (scratch.dirty.empty()) {
      return _scanBlock<false>(block, scratch.costs, scratch.eligible.data());
    }
    return _scanBlock<true>(block, scratch.costs, scratch.eligible.data());
  }

  std::optional<ArcsType> findEnteringArc() {
    if (blockCount_ == 0) return std::nullopt;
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
    return best.best_arc;
  }

  void resetSearch(ArcsType arc) {
    const auto [sourceIndex, targetIndex] =
        detail::denseArcCoordinates(arc, numColumns_);
    nextBlock_.store(sourceIndex * blocksPerRow_ + targetIndex / blockSize_,
                     std::memory_order_relaxed);
  }

 private:
  static void _keepBetter(ScanResult& best, const ScanResult& candidate) {
    if (candidate.min_cost < best.min_cost ||
        (candidate.min_cost == best.min_cost &&
         candidate.best_arc < best.best_arc)) {
      best = candidate;
    }
  }

  void _prepareTreeMask(const Block& block, ScanScratch& scratch) const {
    for (ArcsType offset : scratch.dirty) scratch.eligible[offset] = int8_t{1};
    scratch.dirty.clear();
    if (!arcIndex_) return;
    for (ArcsType arc :
         arcIndex_->treeArcsForSource(static_cast<int>(block.sourceIndex))) {
      if (arc >= block.firstArc && arc < block.firstArc + block.count) {
        const auto offset = arc - block.firstArc;
        scratch.eligible[offset] = int8_t{0};
        scratch.dirty.push_back(offset);
      }
    }
  }

  static ArcsType _blockSizeFor(ArcsType arcCount, uint32_t pricingLanes) {
    constexpr double blocksPerLane = 2.0;
    constexpr ArcsType minimum = 128;
    auto count = std::max(
        ArcsType(std::sqrt(static_cast<double>(arcCount)) /
                 (blocksPerLane * pricingLanes)), minimum);
    constexpr size_t alignment =
        std::lcm(size_t{32}, size_t{64} / sizeof(ArcsType));
    return ((count + alignment - 1) / alignment) * alignment;
  }

  const NodesType numRows_;
  const NodesType numColumns_;
  const ArcsType blockSize_;
  const uint64_t blocksPerRow_;
  const uint64_t blockCount_;
  const Cost* pi_;
  const TreeArcIndex<ArcsType>* arcIndex_;
  const CostProvider& costs_;
  CostThreadPool& pool_;
  std::atomic<uint64_t> nextBlock_{};
  std::vector<ScanResult> results_;

  template <bool HAS_TREE_ARCS = true>
  ScanResult _scanBlock(const Block& block, const Cost* local_costs,
                        const int8_t* states_ptr) const {
    const auto targetNode =
        static_cast<BlockCoordinate>(numRows_) + block.firstTargetIndex;
    const auto* targetPotentials = pi_ + targetNode;
    const double sourcePotential = pi_[block.sourceIndex];
    const auto minimum = simd::ScanReducedCosts(
        local_costs, targetPotentials, sourcePotential,
        HAS_TREE_ARCS ? states_ptr : nullptr, block.count);
    if (minimum.offset < 0) return {};
    const auto arc = static_cast<ArcsType>(block.firstArc + minimum.offset);
    const double scale = std::max({std::abs(sourcePotential),
                                   std::abs(targetPotentials[minimum.offset]),
                                   std::abs(local_costs[minimum.offset])});
    return {static_cast<Cost>(minimum.cost), arc,
            minimum.cost < -REDUCED_COST_EPSILON * scale};
  }
};

}  // namespace fastest_ot
