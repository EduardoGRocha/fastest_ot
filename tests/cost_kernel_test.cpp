#include <gtest/gtest.h>

#include <array>
#include <stdexcept>

#include "fastest_ot/costs.h"
#include "fastest_ot/sparse_costs.h"
#include "indexed_costs.h"

namespace fastest_ot {
namespace {

TEST(CostKernelTest, CsrBlocksReadOnlyStoredEntries) {
  // Given row 1 stores a free route to column 2 and a cost of 7 to column 9
  const std::array<int64_t, 3> offsets{0, 1, 3};
  const std::array<int32_t, 3> columns{0, 2, 9};
  const std::array<double, 3> values{1, 0, 7};
  SparseCostKernel costs(SparseCostKernel::Borrow{}, 2, 10,
                         std::span<const int64_t>(offsets),
                         std::span<const int32_t>(columns), values);

  // When reading both stored costs in row 1 and then just the second one
  const auto* row = costs.blockCosts(1, 0, 2, nullptr);
  const auto* second = costs.blockCosts(1, 1, 1, nullptr);

  // Then both pointers refer directly to the original CSR values.
  EXPECT_EQ(row, values.data() + 1);
  EXPECT_EQ(second, values.data() + 2);
  EXPECT_EQ(costs.rowColumns(1)[1], 9);

  // A dense request must fail before writing to the caller's buffer.
  std::array<double, 8> out{};
  EXPECT_THROW(costs.computeRowSlice(1, 2, 8, out.data()), std::logic_error);
  EXPECT_EQ(out, (std::array<double, 8>{}));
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
