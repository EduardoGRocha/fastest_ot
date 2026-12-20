#include <gtest/gtest.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "fastest_ot/dense_network_simplex.h"

namespace fastest_ot {
namespace {

TEST(DenseLayoutTest, SeparatesArcCoordinatesFromNodeEndpoints) {
  // Given two sources and three targets
  const DenseBipartiteLayout<uint16_t, uint32_t> layout(2, 3);

  // When decoding arc 4
  const auto coordinates = layout.coordinates(4);
  const auto endpoints = layout.endpoints(4);

  // Then the matrix column and target node use their respective numbering
  EXPECT_EQ(coordinates.sourceIndex, 1);
  EXPECT_EQ(coordinates.targetIndex, 1);
  EXPECT_EQ(endpoints.sourceNode, 1);
  EXPECT_EQ(endpoints.targetNode, 3);
}

TEST(DenseLayoutTest, ChecksIndexWidthsAndNeedsOnlyDenseDimensions) {
  // Given layouts whose nodes or arcs exceed the selected index widths
  // When constructing either layout
  // Then construction throws std::invalid_argument
  EXPECT_THROW((DenseBipartiteLayout<uint8_t, uint32_t>(128, 128)),
               std::invalid_argument);
  EXPECT_THROW((DenseBipartiteLayout<uint16_t, uint8_t>(20, 20)),
               std::invalid_argument);

  // Given a balanced 2-by-2 problem described by dimensions alone
  struct Dimensions {
    uint16_t _n1 = 2;
    uint16_t _n2 = 2;
  };
  const double sources[] = {1, 1};
  const double targets[] = {-1, -1};
  const double costs[] = {1, 4, 5, 2};
  DenseNetworkSimplex<Dimensions, double, double, uint16_t, uint32_t> solver(
      Dimensions{}, sources, targets, costs);

  // When running the solver
  const auto status = solver.run();

  // Then it finds the expected optimum
  ASSERT_EQ(status, decltype(solver)::OPTIMAL);
  EXPECT_DOUBLE_EQ(solver.totalCost(), 3);

  // Given maps for the solved instance
  struct Map {
    std::vector<double> values;
    void set(uint32_t id, double value) { values.at(id) = value; }
  };
  Map flows{std::vector<double>(4)}, potentials{std::vector<double>(4)};

  // When exporting flows and potentials
  solver.flowMap(flows);
  solver.potentialMap(potentials);

  // Then the maps agree with the optimal assignment and scalar potentials
  EXPECT_DOUBLE_EQ(flows.values[0], 1);
  EXPECT_DOUBLE_EQ(flows.values[3], 1);
  for (uint16_t i = 0; i < 4; ++i) {
    EXPECT_DOUBLE_EQ(potentials.values[i], solver.potential(i));
  }
}

}  // namespace
}  // namespace fastest_ot
