#include <gtest/gtest.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include "fastest_ot/solver_runner.h"

namespace fastest_ot {
namespace {

TEST(SolverInputTest, RejectsShapesOverflowAndInvalidIterationBudget) {
  // Given valid weights and a value for the pointer-based overload
  const std::vector<double> weights{1, 1};
  const double value = 1;

  // When solving with invalid shapes, dimensions, or iteration budget
  // Then the runner throws std::invalid_argument
  EXPECT_THROW(solve_ot_fastest(weights, weights, std::vector<double>{1}),
               std::invalid_argument);
  EXPECT_THROW(solve_ot_fastest_lazy(weights, weights, std::vector<double>{1},
                                     std::vector<double>{1}, 2),
               std::invalid_argument);
  EXPECT_THROW(solve_ot_fastest(std::numeric_limits<size_t>::max(), 2, &value,
                                &value, &value),
               std::invalid_argument);
  EXPECT_THROW(solve_ot_fastest(1, 1, &value, &value, &value, -1),
               std::invalid_argument);
}

}  // namespace
}  // namespace fastest_ot
