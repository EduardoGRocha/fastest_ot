#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "costs.h"

namespace fastest_ot {

// Own canonical CSR rows. A stored zero is a free route. Only stored
// entries participate in pricing, with their original dense arc IDs.
class SparseCostKernel final : public CostKernel {
 public:
  SparseCostKernel(size_t sources, size_t targets,
                   std::span<const int64_t> rowOffsets,
                   std::span<const int64_t> columns,
                   std::span<const double> costs)
      : targets_(targets),
        offsets_(rowOffsets.begin(), rowOffsets.end()),
        columns_(columns.size()),
        costs_(costs.begin(), costs.end()) {
    if (!sources || !targets || offsets_.empty() ||
        offsets_.size() - 1 != sources || offsets_.front() != 0 ||
        offsets_.back() != std::ssize(columns_) ||
        columns_.size() != costs_.size() ||
        !std::is_sorted(offsets_.begin(), offsets_.end())) {
      throw std::invalid_argument("invalid CSR dimensions or row offsets");
    }
    if (targets - 1 > std::numeric_limits<uint32_t>::max()) {
      throw std::invalid_argument("sparse target count exceeds uint32_t limit");
    }
    for (size_t i = 0; i < sources; ++i) {
      for (auto k = offsets_[i]; k < offsets_[i + 1]; ++k) {
        if (columns[k] < 0 || static_cast<size_t>(columns[k]) >= targets ||
            (k > offsets_[i] && columns[k] <= columns[k - 1])) {
          throw std::invalid_argument(
              "CSR columns must be in range, sorted and unique");
        }
        if (!std::isfinite(costs_[k]) || costs_[k] < 0) {
          throw std::invalid_argument(
              "sparse costs must be finite and nonnegative");
        }
        columns_[k] = static_cast<uint32_t>(columns[k]);
        maxCost_ = std::max(maxCost_, costs_[k]);
      }
    }
  }

  [[nodiscard]] size_t storedCount() const noexcept { return costs_.size(); }

  struct Row {
    std::span<const uint32_t> columns;
    std::span<const double> costs;
  };

  [[nodiscard]] Row row(size_t source) const {
    const auto first = offsets_[source];
    const auto count = offsets_[source + 1] - first;
    return {std::span(columns_).subspan(first, count),
            std::span(costs_).subspan(first, count)};
  }

  void checkShape(size_t sources, size_t targets) const {
    if (sources != offsets_.size() - 1 || targets != targets_) {
      throw std::invalid_argument("sparse costs must match solver dimensions");
    }
  }

  double maxPossibleCost(size_t sources, size_t targets) const override {
    checkShape(sources, targets);
    return maxCost_;
  }

  double computeArc(uint64_t row, uint64_t col) const override {
    const auto k = _lowerBound(row, col);
    if (k == offsets_[row + 1] || columns_[k] != static_cast<uint32_t>(col))
      return std::numeric_limits<double>::infinity();
    return costs_[k];
  }

  // Preserve the full-slice contract for callers without an eligibility mask.
  void computeRowSlice(uint64_t row, uint64_t first, uint64_t count,
                       double* out) const override {
    std::fill_n(out, count, std::numeric_limits<double>::infinity());
    forEachInSlice(row, first, count,
                   [&](size_t offset, double cost) { out[offset] = cost; });
  }

  template <typename Fn>
  void forEachInSlice(uint64_t row, uint64_t first, uint64_t count,
                      Fn fn) const {
    const auto end = static_cast<uint64_t>(first + count);
    for (auto k = _lowerBound(row, first);
         k < offsets_[row + 1] && columns_[k] < end; ++k) {
      fn(columns_[k] - first, costs_[k]);
    }
  }

 private:
  int64_t _lowerBound(uint64_t row, uint64_t col) const {
    const auto begin = columns_.begin() + offsets_[row];
    const auto end = columns_.begin() + offsets_[row + 1];
    return std::lower_bound(begin, end, static_cast<uint32_t>(col)) -
           columns_.begin();
  }

  size_t targets_;
  std::vector<int64_t> offsets_;
  std::vector<uint32_t> columns_;
  std::vector<double> costs_;
  double maxCost_ = 0;
};

}  // namespace fastest_ot
