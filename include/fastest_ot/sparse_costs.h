#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "costs.h"

namespace fastest_ot {

// Read canonical CSR rows. A stored zero is a free route. Only stored
// entries participate in pricing, with their original dense arc IDs.
class SparseCostKernel final : public CostKernel {
  struct Storage {
    std::vector<int64_t> offsets;
    std::vector<int64_t> columns;
    std::vector<double> costs;
  };

 public:
  // The C++ constructor keeps its original snapshot semantics.
  SparseCostKernel(size_t sources, size_t targets,
                   std::span<const int64_t> offsets,
                   std::span<const int64_t> columns,
                   std::span<const double> costs)
      : SparseCostKernel(
            sources, targets,
            std::make_shared<Storage>(Storage{{offsets.begin(), offsets.end()},
                                              {columns.begin(), columns.end()},
                                              {costs.begin(), costs.end()}})) {}

  // Borrowed buffers must remain alive and unchanged for the kernel's lifetime.
  struct Borrow {};
  SparseCostKernel(Borrow, size_t sources, size_t targets, CsrIndices offsets,
                   CsrIndices columns, std::span<const double> costs)
      : targets_(targets), offsets_(offsets), columns_(columns), costs_(costs) {
    if (!sources || !targets || offsets_.empty() ||
        offsets_.size() - 1 != sources || offsets_[0] != 0 ||
        offsets_[sources] != static_cast<int64_t>(columns_.size()) ||
        columns_.size() != costs_.size()) {
      throw std::invalid_argument("invalid CSR dimensions or row offsets");
    }
    if (targets - 1 > std::numeric_limits<uint32_t>::max()) {
      throw std::invalid_argument("sparse target count exceeds uint32_t limit");
    }
    for (size_t i = 0; i < sources; ++i) {
      const auto first = offsets_[i];
      const auto end = offsets_[i + 1];
      if (end < first || end > static_cast<int64_t>(costs.size()))
        throw std::invalid_argument("invalid CSR row offsets");
      for (auto k = first; k < end; ++k) {
        if (columns[k] < 0 || static_cast<size_t>(columns[k]) >= targets ||
            (k > first && columns[k] <= columns[k - 1])) {
          throw std::invalid_argument(
              "CSR columns must be in range, sorted and unique");
        }
        if (!std::isfinite(costs_[k]) || costs_[k] < 0) {
          throw std::invalid_argument(
              "sparse costs must be finite and nonnegative");
        }
        maxCost_ = std::max(maxCost_, costs_[k]);
      }
    }
  }

  [[nodiscard]] size_t storedCount() const noexcept override {
    return costs_.size();
  }

  struct Row {
    CsrIndices columns;
    std::span<const double> costs;
  };

  [[nodiscard]] Row row(size_t source) const {
    const auto first = offsets_[source];
    const auto count = offsets_[source + 1] - first;
    return {columns_.subspan(first, count), costs_.subspan(first, count)};
  }

  bool hasExplicitColumns() const noexcept override { return true; }
  bool needsScratch() const noexcept override { return false; }
  CsrIndices rowColumns(size_t source) const override {
    return row(source).columns;
  }
  const double* blockCosts(uint64_t source, uint64_t offset, uint64_t,
                           double*) const override {
    return costs_.subspan(offsets_[source] + offset).data();
  }

  void checkShape(size_t sources, size_t targets) const override {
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
    const auto end = first + count;
    for (auto k = _lowerBound(row, first);
         k < offsets_[row + 1] && static_cast<uint64_t>(columns_[k]) < end;
         ++k) {
      out[columns_[k] - first] = costs_[k];
    }
  }

 private:
  SparseCostKernel(size_t sources, size_t targets,
                   std::shared_ptr<Storage> storage)
      : SparseCostKernel(Borrow{}, sources, targets,
                         std::span<const int64_t>(storage->offsets),
                         std::span<const int64_t>(storage->columns),
                         storage->costs) {
    storage_ = std::move(storage);
  }

  int64_t _lowerBound(uint64_t source, uint64_t col) const {
    return offsets_[source] + rowColumns(source).lowerBound(col);
  }

  std::shared_ptr<const Storage> storage_;
  size_t targets_;
  CsrIndices offsets_;
  CsrIndices columns_;
  std::span<const double> costs_;
  double maxCost_ = 0;
};

}  // namespace fastest_ot
