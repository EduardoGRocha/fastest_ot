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
#include <variant>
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
  // For a sparse row firstArc is the dense row base and count is its stored
  // degree. The CSR columns map compact SIMD offsets back to target indices.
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
    std::span<const uint32_t> columns;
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
                            CostThreadPool& pool,
                            std::optional<uint32_t> sparsePricingMultiplier = std::nullopt)
      : numRows_(numRows),
        numColumns_(numColumns),
        realArcCount_(realArcCount),
        blockSize_(_blockSizeFor(realArcCount, pool.numThreads())),
        blocksPerRow_((static_cast<uint64_t>(numColumns) + blockSize_ - 1) /
                      blockSize_),
        blockCount_(static_cast<uint64_t>(numRows) * blocksPerRow_),
        pi_(potentials),
        arcIndex_(treeArcs),
        costs_(costs),
        pool_(pool),
        results_(pool_.numThreads()) {
    if (const auto* sparse = costs_.sparse()) {
      for (BlockCoordinate row = 0; row < numRows_; ++row) {
        if (!sparse->row(row).columns.empty()) sparseRows_.push_back(row);
      }
      // POT's block search counts stored arcs, including basic arcs. Finish
      // the current row so a single SIMD scan never crosses source nodes.
      // Split the combined target across workers, rounding to whole rows.
      const uint64_t base = std::max<uint64_t>(
          10, static_cast<uint64_t>(
                  std::sqrt(static_cast<double>(sparse->storedCount()))));
      const uint64_t multiplier =
          sparsePricingMultiplier.value_or(pool_.numThreads() > 1 ? 4 : 1);
      const uint64_t budget = multiplier * base;
      sparseBudget_ = std::max<uint64_t>(10, budget / pool_.numThreads());
      blockCount_ = sparseRows_.size();
      if (blockCount_ > 0) {
        const uint64_t avgRow = std::max<uint64_t>(
            1, sparse->storedCount() / blockCount_);
        sparseChunkRows_ = std::clamp<uint64_t>(
            (sparseBudget_ + avgRow - 1) / avgRow, 1, 64);
      }
      if (arcIndex_) {
        sparseTreeOffsets_.resize(numRows_);
        for (const auto row : sparseRows_) {
          for (const ArcsType arc :
               arcIndex_->treeArcsForSource(static_cast<int>(row))) {
            onSparseTreeInsert(arc);
          }
        }
      }
    }
  }

  void onSparseTreeInsert(ArcsType arc) {
    if (sparseTreeOffsets_.empty() || arc >= realArcCount_) return;
    const auto [row, col] = detail::denseArcCoordinates(arc, numColumns_);
    if (const auto pos = _sparseOffset(row, col)) {
      auto& entry = sparseTreeOffsets_[row];
      if (auto* sb = std::get_if<SmallOffsetBuf>(&entry)) {
        if (sb->size < SmallOffsetBuf::kInlineCap) {
          sb->data[sb->size++] = *pos;
          return;
        }
        std::vector<uint32_t> vec(sb->data.begin(),
                                  sb->data.begin() + SmallOffsetBuf::kInlineCap);
        vec.push_back(*pos);
        entry = std::move(vec);
      } else {
        std::get<std::vector<uint32_t>>(entry).push_back(*pos);
      }
    }
  }

  void onSparseTreeErase(ArcsType arc) {
    if (sparseTreeOffsets_.empty() || arc >= realArcCount_) return;
    const auto [row, col] = detail::denseArcCoordinates(arc, numColumns_);
    if (const auto pos = _sparseOffset(row, col)) {
      auto& entry = sparseTreeOffsets_[row];
      if (auto* sb = std::get_if<SmallOffsetBuf>(&entry)) {
        for (int i = 0; i < sb->size; ++i) {
          if (sb->data[i] == *pos) {
            sb->data[i] = sb->data[--sb->size];
            return;
          }
        }
      } else {
        auto& vec = std::get<std::vector<uint32_t>>(entry);
        for (size_t i = 0; i < vec.size(); ++i) {
          if (vec[i] == *pos) {
            vec[i] = vec.back();
            vec.pop_back();
            return;
          }
        }
      }
    }
  }

  [[nodiscard]] uint64_t blockCount() const noexcept { return blockCount_; }
  [[nodiscard]] uint64_t nextBlock() const noexcept {
    if (costs_.sparse()) return sparseCursor_;
    return blockCount_
               ? nextBlock_.load(std::memory_order_relaxed) % blockCount_
               : 0;
  }

  [[nodiscard]] Block describeBlock(uint64_t blockIndex) const {
    if (!blockCount_) throw std::out_of_range("no pricing blocks");
    blockIndex %= blockCount_;
    if (const auto* sparse = costs_.sparse()) {
      const auto row = sparseRows_[blockIndex];
      return {blockIndex, static_cast<ArcsType>(row) * numColumns_,
              static_cast<ArcsType>(sparse->row(row).columns.size()), row, 0};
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
    if (const auto* sparse = costs_.sparse()) {
      const auto row = sparse->row(block.sourceIndex);
      scratch.columns = row.columns;
      scratch.costs = row.costs.data();
      return;
    }
    scratch.columns = {};
    if (costs_.needsScratch() && scratch.buffer.size() < blockSize_) {
      scratch.buffer.resize(blockSize_);
    }
    scratch.costs = costs_.blockCosts(block.sourceIndex, block.firstTargetIndex,
                                     block.count, scratch.buffer.data());
  }

  // Only call while potentials and membership are stable for this search.
  ScanResult scanPreparedBlock(const Block& block, ScanScratch& scratch) const {
    if (scratch.eligible.size() < block.count) {
      scratch.eligible.resize(block.count, int8_t{1});
    }
    if (!scratch.columns.empty()) {
      _prepareTreeMask<true>(block, scratch);
      // Costs are contiguous in CSR. Pack only the changing potentials.
      const auto* targets = pi_ + numRows_;
      if (scratch.buffer.size() < block.count) scratch.buffer.resize(block.count);
      for (size_t i = 0; i < block.count; ++i) {
        scratch.buffer[i] = targets[scratch.columns[i]];
      }
      return _scanBlock<true>(block, scratch, scratch.buffer.data());
    }
    _prepareTreeMask<false>(block, scratch);
    return _scanBlock<false>(block, scratch, pi_ + numRows_ + block.firstTargetIndex);
  }

  std::optional<ArcsType> findEnteringArc() {
    if (blockCount_ == 0) return std::nullopt;
    if (costs_.sparse()) {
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
    return best.best_arc;
  }

  void resetSearch(ArcsType arc) {
    const auto [sourceIndex, targetIndex] =
        detail::denseArcCoordinates(arc, numColumns_);
    if (costs_.sparse()) {
      const auto row = std::lower_bound(sparseRows_.begin(), sparseRows_.end(), sourceIndex);
      sparseCursor_ = row == sparseRows_.end() ? 0 : row - sparseRows_.begin();
      return;
    }
    nextBlock_.store(sourceIndex * blocksPerRow_ + targetIndex / blockSize_,
                     std::memory_order_relaxed);
  }

 private:
  std::optional<ArcsType> _findSparseEnteringArc() {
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
          if (best.found) return best.best_arc;
          priced = 0;
        }
      }
      // The last partial group still participates in the optimality check.
      if (best.found) return best.best_arc;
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
    return best.best_arc;
  }

  static void _keepBetter(ScanResult& best, const ScanResult& candidate) {
    if (candidate.min_cost < best.min_cost ||
        (candidate.min_cost == best.min_cost &&
         candidate.best_arc < best.best_arc)) {
      best = candidate;
    }
  }

  template <bool SPARSE>
  void _prepareTreeMask(const Block& block, ScanScratch& scratch) const {
    for (ArcsType offset : scratch.dirty) scratch.eligible[offset] = int8_t{1};
    scratch.dirty.clear();
    if (!arcIndex_) return;
    if constexpr (SPARSE) {
      const auto& entry = sparseTreeOffsets_[block.sourceIndex];
      const auto mark = [&](uint32_t offset) {
        scratch.eligible[offset] = 0;
        scratch.dirty.push_back(static_cast<ArcsType>(offset));
      };
      if (const auto* sb = std::get_if<SmallOffsetBuf>(&entry)) {
        for (int i = 0; i < sb->size; ++i) mark(sb->data[i]);
      } else {
        for (uint32_t offset : std::get<std::vector<uint32_t>>(entry)) {
          mark(offset);
        }
      }
      return;
    }
    for (ArcsType arc :
         arcIndex_->treeArcsForSource(static_cast<int>(block.sourceIndex))) {
      const ArcsType offset = arc - block.firstArc;
      if (arc < block.firstArc || offset >= block.count) continue;
      scratch.eligible[offset] = 0;
      scratch.dirty.push_back(offset);
    }
  }

  [[nodiscard]] std::optional<uint32_t> _sparseOffset(uint64_t row,
                                                      uint64_t col) const {
    const auto columns = costs_.sparse()->row(row).columns;
    const auto key = static_cast<uint32_t>(col);
    const auto it = std::lower_bound(columns.begin(), columns.end(), key);
    if (it == columns.end() || *it != key) return std::nullopt;
    return static_cast<uint32_t>(it - columns.begin());
  }

  struct SmallOffsetBuf {
    static constexpr int kInlineCap =
        (sizeof(std::vector<uint32_t>) - sizeof(int8_t)) / sizeof(uint32_t);
    std::array<uint32_t, kInlineCap> data{};
    int8_t size = 0;
  };
  using OffsetEntry = std::variant<SmallOffsetBuf, std::vector<uint32_t>>;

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
  const ArcsType realArcCount_;
  const ArcsType blockSize_;
  const uint64_t blocksPerRow_;
  uint64_t blockCount_;
  std::vector<BlockCoordinate> sparseRows_;
  std::vector<OffsetEntry> sparseTreeOffsets_;
  uint64_t sparseBudget_ = 0;
  uint64_t sparseChunkRows_ = 1;
  ScanScratch sparseScratch_;
  uint64_t sparseCursor_ = 0;
  const Cost* pi_;
  const TreeArcIndex<ArcsType>* arcIndex_;
  const CostProvider& costs_;
  CostThreadPool& pool_;
  std::atomic<uint64_t> nextBlock_{};
  std::vector<ScanResult> results_;

  template <bool SPARSE>
  ScanResult _scanBlock(const Block& block, const ScanScratch& scratch,
                        const double* targetPotentials) const {
    const auto source = pi_[block.sourceIndex];
    const auto* mask = scratch.dirty.empty() ? nullptr : scratch.eligible.data();
    const auto minimum = simd::ScanReducedCosts(
        scratch.costs, targetPotentials, source, mask, block.count);
    if (minimum.offset < 0) return {};
    auto offset = static_cast<ArcsType>(minimum.offset);
    if constexpr (SPARSE) offset = static_cast<ArcsType>(scratch.columns[offset]);
    const auto arc = block.firstArc + offset;
    const auto target = targetPotentials[minimum.offset];
    const auto cost = scratch.costs[minimum.offset];
    const auto reduced = minimum.cost;
    const double scale = std::max({std::abs(source), std::abs(target), std::abs(cost)});
    return {static_cast<Cost>(reduced), arc, reduced < -REDUCED_COST_EPSILON * scale};
  }
};

}  // namespace fastest_ot
