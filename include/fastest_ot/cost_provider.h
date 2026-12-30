#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

#include "costs.h"
#include "dense_bipartite_layout.h"
#include "sparse_costs.h"
#include "timers.h"

namespace fastest_ot {

// Immutable real-arc cost source. Buffers and scheduling belong to callers;
// artificial-arc costs belong to the simplex solver. Matrix storage is
// borrowed.
class CostProvider {
 public:
  static CostProvider FromMatrix(const double* matrix, uint64_t sources,
                                 uint64_t targets) {
    if (!matrix) throw std::invalid_argument("cost matrix must not be null");
    return CostProvider(matrix, nullptr, sources, targets);
  }

  static CostProvider FromKernel(std::shared_ptr<CostKernel> kernel,
                                 uint64_t sources, uint64_t targets) {
    if (!kernel) throw std::invalid_argument("cost kernel must not be null");
    return CostProvider(nullptr, std::move(kernel), sources, targets);
  }

  [[nodiscard]] uint64_t numSources() const noexcept { return numSources_; }
  [[nodiscard]] uint64_t numTargets() const noexcept { return numTargets_; }
  [[nodiscard]] bool needsScratch() const noexcept { return !matrix_; }

  [[nodiscard]] const SparseCostKernel* sparse() const noexcept {
    return sparse_;
  }

  [[nodiscard]] double arcCost(uint64_t arc) const {
    if (matrix_) return matrix_[arc];
    const auto [sourceIndex, targetIndex] =
        detail::denseArcCoordinates(arc, numTargets_);
    return kernel_->computeArc(sourceIndex, targetIndex);
  }

  // A block is a contiguous slice of one row. The lazy result is written to
  // caller-owned scratch; eager access returns the original matrix directly.
  [[nodiscard]] const double* blockCosts(uint64_t source, uint64_t firstCol,
                                         uint64_t count, double* scratch) const {
    if (matrix_) return matrix_ + source * numTargets_ + firstCol;
    AggTimer timer(COST);
    kernel_->computeRowSlice(source, firstCol, count, scratch);
    return scratch;
  }

  [[nodiscard]] double maxCostBound() const {
    if (!matrix_) return kernel_->maxPossibleCost(numSources_, numTargets_);
    return *std::max_element(matrix_, matrix_ + numSources_ * numTargets_);
  }

 private:
  CostProvider(const double* matrix, std::shared_ptr<CostKernel> kernel,
               uint64_t sources, uint64_t targets)
      : numSources_(sources),
        numTargets_(targets),
        matrix_(matrix),
        kernel_(std::move(kernel)),
        sparse_(dynamic_cast<const SparseCostKernel*>(kernel_.get())) {
    if (sparse_) sparse_->checkShape(sources, targets);
    if (!sources || !targets) {
      throw std::invalid_argument("source and target counts must be positive");
    }
    if (sources > std::numeric_limits<uint64_t>::max() / targets) {
      throw std::invalid_argument("cost matrix dimensions overflow arc count");
    }
  }

  uint64_t numSources_;
  uint64_t numTargets_;
  const double* matrix_;
  std::shared_ptr<CostKernel> kernel_;
  const SparseCostKernel* sparse_;
};

}  // namespace fastest_ot
