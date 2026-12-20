#include <gtest/gtest.h>

#include <array>
#include <memory>
#include <stdexcept>

#include "fastest_ot/cost_provider.h"
#include "indexed_costs.h"

namespace fastest_ot {
namespace {

TEST(CostProviderTest, MatrixSlicesBorrowStorageWithoutCopying) {
  // Given a matrix-backed provider
  const double matrix[] = {0, 1, 2, 10, 11, 12};
  auto provider = CostProvider::FromMatrix(matrix, 2, 3);

  // When requesting a slice from the second row
  const auto* slice = provider.blockCosts(1, 1, 2, nullptr);

  // Then the slice borrows the matrix storage
  EXPECT_EQ(slice, matrix + 4);
  EXPECT_EQ(provider.arcCost(4), 11);
  EXPECT_EQ(provider.maxCostBound(), 12);
  EXPECT_FALSE(provider.needsScratch());
}

TEST(CostProviderTest, LazySlicesAndScalarAccessUseSameIndexConvention) {
  // Given a kernel-backed provider and scratch storage
  auto provider =
      CostProvider::FromKernel(std::make_shared<IndexedCosts>(), 2, 3);
  std::array<double, 2> scratch{};

  // When requesting a slice from the second row
  const auto* slice = provider.blockCosts(1, 1, 2, scratch.data());

  // Then the provider fills scratch with the same costs as scalar access
  EXPECT_EQ(slice, scratch.data());
  EXPECT_EQ(scratch[0], provider.arcCost(4));
  EXPECT_EQ(scratch[1], 12);
  EXPECT_EQ(provider.maxCostBound(), 12);
  EXPECT_TRUE(provider.needsScratch());
}

TEST(CostProviderTest, RejectsNullCostsAndEmptyDimensions) {
  // Given a one-entry matrix
  const double matrix[] = {1};

  // When constructing a provider with missing storage or an empty dimension
  // Then construction throws std::invalid_argument
  EXPECT_THROW(CostProvider::FromMatrix(nullptr, 1, 1), std::invalid_argument);
  EXPECT_THROW(CostProvider::FromMatrix(matrix, 0, 1), std::invalid_argument);
  EXPECT_THROW(CostProvider::FromKernel(nullptr, 1, 1), std::invalid_argument);
}

}  // namespace
}  // namespace fastest_ot
