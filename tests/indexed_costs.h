#pragma once

#include <cstddef>
#include <cstdint>

#include "fastest_ot/costs.h"

namespace fastest_ot {

class IndexedCosts final : public CostKernel {
 public:
  void computeRowSlice(uint64_t row, uint64_t col, uint64_t count,
                       double* out) const override {
    for (uint64_t i = 0; i < count; ++i) out[i] = computeArc(row, col + i);
  }
  double computeArc(uint64_t row, uint64_t col) const override {
    return row * 10 + col;
  }
  double maxPossibleCost(size_t n, size_t m) const override {
    return computeArc(n - 1, m - 1);
  }
};

}  // namespace fastest_ot
