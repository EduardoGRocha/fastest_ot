#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "fastest_ot/dense_network_simplex.h"
#include "fastest_ot/full_bipartitegraph.h"

namespace fastest_ot {
namespace {

using SmallGraph = FullBipartiteDigraph<uint16_t, uint32_t>;
using SmallSolver =
    DenseNetworkSimplex<SmallGraph, double, double, uint16_t, uint32_t>;

TEST(SparseCostsTest, MissingRoutesCanPreventBalancedTransport) {
  const std::vector<int64_t> offsets{0, 2, 3};
  const std::vector<int64_t> columns{0, 1, 1};
  const std::vector<double> costs{0, 3, 1};
  auto kernel =
      std::make_shared<SparseCostKernel>(2, 2, offsets, columns, costs);
  const double targets[] = {-.5, -.5};
  const double feasible[] = {.6, .4};
  const double blocked[] = {.4, .6};

  SmallSolver allowed(SmallGraph(2, 2), feasible, targets, kernel);
  SmallSolver infeasible(SmallGraph(2, 2), blocked, targets, kernel);

  ASSERT_EQ(allowed.run(100), SmallSolver::OPTIMAL);
  EXPECT_NEAR(allowed.totalCost(), .7, 1e-12);
  EXPECT_EQ(allowed.flow(2), 0);
  EXPECT_EQ(infeasible.run(100), SmallSolver::INFEASIBLE);
}

struct TinyTransportCase {
  uint16_t numSources;
  uint16_t numTargets;
  double positiveWeightObjective;
};

using TinyTransportTest =
    testing::TestWithParam<std::tuple<TinyTransportCase, bool, bool>>;

double TinyTransportCost(uint64_t row, uint64_t column) {
  const double distance = static_cast<double>(row) - static_cast<double>(column);
  return 1 + distance * distance;
}

TEST_P(TinyTransportTest, SolvesWithExpectedCostAndMarginals) {
  // Given a tiny balanced problem with positive or all-zero weights
  const auto [problem, zeroWeights, lazy] = GetParam();
  const auto [numSources, numTargets, positiveWeightObjective] = problem;
  const std::vector<double> sources(numSources, zeroWeights ? 0 : numTargets);
  const std::vector<double> targets(numTargets, zeroWeights ? 0 : -numSources);
  std::vector<double> matrix(numSources * numTargets);
  for (uint32_t row = 0; row < numSources; ++row) {
    for (uint32_t column = 0; column < numTargets; ++column) {
      matrix[row * numTargets + column] = TinyTransportCost(row, column);
    }
  }
  auto slice = [](uint64_t row, uint64_t firstColumn, uint64_t count,
                  double* out, void*) {
    for (uint64_t offset = 0; offset < count; ++offset) {
      out[offset] = TinyTransportCost(row, firstColumn + offset);
    }
  };
  auto costs = lazy
                   ? CostProvider::FromKernel(
                         std::make_shared<CallbackKernel>(slice, nullptr, 5.0),
                         numSources, numTargets)
                   : CostProvider::FromMatrix(matrix.data(), numSources,
                                              numTargets);
  SmallSolver solver(SmallGraph(numSources, numTargets), sources.data(),
                     targets.data(), std::move(costs));

  // When solving within a finite pivot budget
  const auto status = solver.run(100);

  // Then the solver reaches the known optimum with feasible flows
  ASSERT_EQ(status, SmallSolver::OPTIMAL);
  EXPECT_DOUBLE_EQ(solver.totalCost(),
                   zeroWeights ? 0 : positiveWeightObjective);
  std::vector<double> targetFlows(numTargets, 0);
  for (uint32_t row = 0; row < numSources; ++row) {
    double sourceFlow = 0;
    for (uint32_t column = 0; column < numTargets; ++column) {
      const auto flow = solver.flow(row * numTargets + column);
      EXPECT_GE(flow, 0);
      sourceFlow += flow;
      targetFlows[column] += flow;
    }
    EXPECT_DOUBLE_EQ(sourceFlow, sources[row]);
  }
  for (uint32_t column = 0; column < numTargets; ++column) {
    EXPECT_DOUBLE_EQ(targetFlows[column], -targets[column]);
  }
}

std::string TinyTransportName(
    const testing::TestParamInfo<TinyTransportTest::ParamType>& info) {
  const auto [problem, zeroWeights, lazy] = info.param;
  return std::to_string(problem.numSources) + "x" +
         std::to_string(problem.numTargets) +
         (zeroWeights ? "_ZeroWeights" : "_PositiveWeights") +
         (lazy ? "_Lazy" : "_Eager");
}

// With squared distances on a line, matching mass in index order is optimal.
INSTANTIATE_TEST_SUITE_P(
    ShapesAndModes, TinyTransportTest,
    testing::Combine(testing::Values(TinyTransportCase{1, 1, 1},
                                     TinyTransportCase{1, 3, 8},
                                     TinyTransportCase{3, 1, 8},
                                     TinyTransportCase{2, 2, 4},
                                     TinyTransportCase{2, 3, 9},
                                     TinyTransportCase{3, 2, 9}),
                     testing::Bool(), testing::Bool()),
    TinyTransportName);

TEST(SimplexPivotTest, ResumedPivotsMatchExhaustiveAssignmentAndDualBounds) {
  // Given a balanced assignment problem and its exhaustive optimum
  const double matrix[] = {0, 0, 0, 0, 1, 4, 6, 8, 8, 2, 5, 7, 7, 6, 3, 4};
  const double sources[] = {1, 1, 1, 1};
  const double targets[] = {-1, -1, -1, -1};
  std::array<int, 4> permutation{0, 1, 2, 3};
  double expected = 1e9;
  do {
    double value = 0;
    for (int row = 0; row < 4; ++row)
      value += matrix[row * 4 + permutation[row]];
    expected = std::min(expected, value);
  } while (std::next_permutation(permutation.begin(), permutation.end()));

  for (bool lazy : {false, true}) {
    auto slice = [](uint64_t row, uint64_t col, uint64_t count, double* out,
                    void* context) {
      std::copy_n(static_cast<const double*>(context) + row * 4 + col, count,
                  out);
    };
    auto provider =
        lazy ? CostProvider::FromKernel(
                   std::make_shared<CallbackKernel>(
                       slice, nullptr, nullptr, const_cast<double*>(matrix)),
                   4, 4)
             : CostProvider::FromMatrix(matrix, 4, 4);
    SmallSolver solver(SmallGraph(4, 4), sources, targets, std::move(provider));

    // When running one pivot
    auto status = solver.run(1);

    // Then the solver reaches its iteration limit
    EXPECT_EQ(status, SmallSolver::MAX_ITER_REACHED);

    // When resuming in single-pivot batches
    int batches = 1;
    while (status == SmallSolver::MAX_ITER_REACHED && batches++ < 100) {
      status = solver.run(1);
    }

    // Then the result matches the exhaustive optimum and obeys the dual bounds
    ASSERT_EQ(status, SmallSolver::OPTIMAL);
    EXPECT_DOUBLE_EQ(solver.totalCost(), expected);
    EXPECT_EQ(solver.run(1), SmallSolver::OPTIMAL);
    for (uint16_t row = 0; row < 4; ++row) {
      double sum = 0;
      for (uint16_t col = 0; col < 4; ++col) {
        const auto arc = row * 4 + col;
        sum += solver.flow(arc);
        EXPECT_GE(solver.flow(arc), 0);
        const double reduced =
            matrix[arc] + solver.potential(row) - solver.potential(4 + col);
        EXPECT_GE(reduced, -1e-10);
        if (solver.flow(arc) > 0) EXPECT_NEAR(reduced, 0, 1e-10);
      }
      EXPECT_DOUBLE_EQ(sum, 1);
    }
    for (uint16_t col = 0; col < 4; ++col) {
      double sum = 0;
      for (uint16_t row = 0; row < 4; ++row) sum += solver.flow(row * 4 + col);
      EXPECT_DOUBLE_EQ(sum, 1);
    }
  }
}

TEST(SolverInputTest, ReportsUnbalancedMassAndRejectsInvalidWeights) {
  // Given a problem with unequal source and target masses
  const double matrix[] = {1};
  const double source[] = {2};
  const double target[] = {-1};

  // When constructing the solver
  try {
    SmallSolver solver(SmallGraph(1, 1), source, target, matrix);
    FAIL() << "unbalanced instance accepted";
  } catch (const std::invalid_argument& error) {
    // Then the exception reports the imbalance and both masses
    EXPECT_NE(std::string(error.what()).find("unbalanced transport"),
              std::string::npos);
    EXPECT_NE(std::string(error.what()).find("source mass=2"),
              std::string::npos);
    EXPECT_NE(std::string(error.what()).find("target mass=1"),
              std::string::npos);
  }

  // Given negative and non-finite source weights
  const double negative[] = {-1};
  const double nan[] = {std::numeric_limits<double>::quiet_NaN()};

  // When constructing a solver with invalid or missing source weights
  // Then construction throws std::invalid_argument
  EXPECT_THROW((SmallSolver(SmallGraph(1, 1), negative, target, matrix)),
               std::invalid_argument);
  EXPECT_THROW((SmallSolver(SmallGraph(1, 1), nan, target, matrix)),
               std::invalid_argument);
  EXPECT_THROW((SmallSolver(SmallGraph(1, 1), nullptr, target, matrix)),
               std::invalid_argument);
}

TEST(SimplexPivotTest, ZeroWeightsPreserveUncapacitatedDegeneratePivots) {
  // Given a balanced problem with a zero-weight source and target
  const double sources[] = {1, 0, 1};
  const double targets[] = {-1, 0, -1};
  const double matrix[] = {5, 2, 1, 9, 8, 7, 2, 1, 6};
  SmallSolver solver(SmallGraph(3, 3), sources, targets, matrix);

  // When running the solver
  const auto status = solver.run();

  // Then it finds the expected optimum with no flow at the zero-weight nodes
  ASSERT_EQ(status, SmallSolver::OPTIMAL);
  EXPECT_DOUBLE_EQ(solver.totalCost(), 3);
  EXPECT_DOUBLE_EQ(solver.flow(2), 1);
  EXPECT_DOUBLE_EQ(solver.flow(6), 1);
  for (uint32_t i = 0; i < 3; ++i) {
    EXPECT_DOUBLE_EQ(solver.flow(3 + i), 0);
    EXPECT_DOUBLE_EQ(solver.flow(i * 3 + 1), 0);
  }
}

}  // namespace
}  // namespace fastest_ot
