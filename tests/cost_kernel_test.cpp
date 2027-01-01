#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <stdexcept>

#include "fastest_ot/costs.h"
#include "fastest_ot/sparse_costs.h"
#include "indexed_costs.h"

namespace fastest_ot {
namespace {

TEST(CostKernelTest, CsrBlocksBorrowStoredCostsAndSlicesUsePhysicalColumns) {
  // Given native 32-bit columns and 64-bit row offsets
  const std::array<int64_t, 3> offsets{0, 1, 3};
  const std::array<int32_t, 3> columns{0, 2, 9};
  const std::array<double, 3> values{1, 0, 7};
  SparseCostKernel costs(SparseCostKernel::Borrow{}, 2, 10,
                         std::span<const int64_t>(offsets),
                         std::span<const int32_t>(columns), values);

  // When reading the second stored route and its surrounding dense slice
  const auto* block = costs.blockCosts(1, 1, 1, nullptr);
  std::array<double, 8> out;
  costs.computeRowSlice(1, 2, 8, out.data());

  // Then pricing reads original storage and the full slice preserves holes
  EXPECT_EQ(block, values.data() + 2);
  EXPECT_EQ(costs.rowColumns(1)[1], 9);
  EXPECT_EQ(out.front(), 0);
  EXPECT_TRUE(std::isinf(out[1]));
  EXPECT_EQ(out.back(), 7);
}

TEST(CostKernelTest, MatrixSlicesBorrowStorageWithoutCopying) {
  // Given a matrix-backed kernel
  const double matrix[] = {0, 1, 2, 10, 11, 12};
  DenseCost costs(matrix, 2, 3);

  // When requesting a slice from the second row
  const auto* slice = costs.blockCosts(1, 1, 2, nullptr);

  // Then the slice borrows the matrix storage
  EXPECT_EQ(slice, matrix + 4);
  EXPECT_EQ(costs.computeArc(1, 1), 11);
  EXPECT_EQ(costs.maxPossibleCost(2, 3), 12);
  EXPECT_FALSE(costs.needsScratch());
}

TEST(CostKernelTest, LazySlicesAndScalarAccessUseSameIndexConvention) {
  // Given a lazy kernel and scratch storage
  IndexedCosts costs;
  std::array<double, 2> scratch{};

  // When requesting a slice from the second row
  const auto* slice = costs.blockCosts(1, 1, 2, scratch.data());

  // Then the kernel fills scratch with the same costs as scalar access
  EXPECT_EQ(slice, scratch.data());
  EXPECT_EQ(scratch[0], costs.computeArc(1, 1));
  EXPECT_EQ(scratch[1], 12);
  EXPECT_EQ(costs.maxPossibleCost(2, 3), 12);
  EXPECT_TRUE(costs.needsScratch());
}

TEST(CostKernelTest, RejectsNullCostsAndEmptyDimensions) {
  // Given a one-entry matrix
  const double matrix[] = {1};

  // When constructing a kernel with missing storage or an empty dimension
  // Then construction throws std::invalid_argument
  EXPECT_THROW(DenseCost(nullptr, 1, 1), std::invalid_argument);
  EXPECT_THROW(DenseCost(matrix, 0, 1), std::invalid_argument);
  EXPECT_THROW(DenseCost(matrix, 1, 1).checkShape(2, 1), std::invalid_argument);
}

}  // namespace
}  // namespace fastest_ot
