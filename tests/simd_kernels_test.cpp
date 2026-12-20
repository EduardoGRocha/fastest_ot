#include <gtest/gtest.h>
#include <hwy/targets.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "fastest_ot/costs.h"
#include "fastest_ot/simd_kernels.h"

namespace fastest_ot {
namespace {

TEST(SimdKernelsTest, SupportedTargetsAgreeOnDistancesAndMaskedTails) {
  struct ResetTargets {
    ~ResetTargets() { hwy::SetSupportedTargetsForTest(0); }
  } resetTargets;
  constexpr size_t dimensions = 10;
  constexpr size_t columns = 139;
  const std::array<double, dimensions> source{};
  std::array<double, dimensions * columns> targets{};
  for (size_t i = 0; i < targets.size(); ++i) {
    targets[i] = static_cast<double>(i % 19) * 0.125;
  }

  for (const auto target : hwy::SupportedAndGeneratedTargets()) {
    SCOPED_TRACE(hwy::TargetName(target));
    hwy::SetSupportedTargetsForTest(target);
    EuclideanKernel euclidean(source.data(), 1, targets.data(), columns, dimensions);
    L1Kernel l1(source.data(), 1, targets.data(), columns, dimensions);
    SquaredEuclideanKernel squared(source.data(), 1, targets.data(), columns,
                                   dimensions);
    for (const CostKernel* kernel : std::array<const CostKernel*, 3>{
             &euclidean, &l1, &squared}) {
      std::array<double, columns> output{};
      output.front() = -123.0;
      output.back() = -123.0;
      kernel->computeRowSlice(0, 1, columns - 2, output.data() + 1);
      EXPECT_EQ(output.front(), -123.0);
      EXPECT_EQ(output.back(), -123.0);
      for (size_t col = 1; col + 1 < columns; ++col) {
        EXPECT_NEAR(output[col], kernel->computeArc(0, col), 1e-12);
      }
    }

    const double cost[] = {2, 0, 1};
    const double potentials[] = {0, 3, 2};
    const int8_t eligible[] = {1, 0, 1};
    const auto masked = simd::ScanReducedCosts(cost, potentials, 0, eligible, 3);
    const auto unmasked = simd::ScanReducedCosts(cost, potentials, 0, nullptr, 3);
    EXPECT_EQ(masked.offset, 2);
    EXPECT_DOUBLE_EQ(masked.cost, -1);
    EXPECT_EQ(unmasked.offset, 1);
    EXPECT_DOUBLE_EQ(unmasked.cost, -3);
  }
}

}  // namespace
}  // namespace fastest_ot
