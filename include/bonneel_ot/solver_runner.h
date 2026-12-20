// fastestOT integration wrapper for Nicolas Bonneel’s implementation.
// Upstream: https://github.com/nbonneel/network_simplex

#pragma once

#include <limits>
#include <stdexcept>
#include <vector>

#include "bonneel_ot/full_bipartitegraph.h"
#include "bonneel_ot/network_simplex_simple.h"
#include "timers.h"

namespace bonneel_ot {

static constexpr int UNLIMITED_ITERATIONS{0};

/**
 * @brief Solve an optimal transport problem using Bonneel's network simplex.
 *
 * Accepts raw pointers. Costs are set per-arc (no dense cost matrix helper
 * in this variant). Targets are negated internally as required by the solver.
 *
 * @param n        Number of source nodes
 * @param m        Number of target nodes
 * @param sources  Pointer to source supplies (size: n)
 * @param targets  Pointer to target demands (size: m)
 * @param costs    Row-major cost matrix pointer (size: n * m)
 * @return The total optimal transport cost
 */
inline double solve_ot_bonneel(size_t n, size_t m, const double* sources,
                               const double* targets, const double* costs) {
  using Graph = FullBipartiteDigraph;
  using ArcT = int64_t;
  using Simplex =
      NetworkSimplexSimple<Graph, double, double, ArcT>;

  Graph graph(static_cast<int>(n), static_cast<int>(m));
  Simplex net(graph, /*arc_mixing=*/true,
              static_cast<int>(n + m),
              static_cast<ArcT>(n * m));

  ArcT idarc = 0;
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < m; ++j) {
      net.setCost(graph.arcFromId(idarc), costs[i * m + j]);
      ++idarc;
    }
  }

  std::vector<double> targets_neg(m);
  for (size_t j = 0; j < m; ++j) targets_neg[j] = -targets[j];

  net.supplyMap(sources, static_cast<int>(n), targets_neg.data(),
                static_cast<int>(m));

  Timer t("solve_ot_bonneel " + std::to_string(n) + "_" + std::to_string(m) );
  auto status = net.run();
  if (status != Simplex::OPTIMAL) {
    throw std::runtime_error("bonneel_ot solver did not reach OPTIMAL status");
  }

  return net.totalCost();
}

/**
 * @brief Solve an optimal transport problem using std::vector references.
 */
inline double solve_ot_bonneel(const std::vector<double>& sources,
                               const std::vector<double>& targets,
                               const std::vector<double>& costs) {
  return solve_ot_bonneel(sources.size(), targets.size(), sources.data(),
                          targets.data(), costs.data());
}

}  // namespace bonneel_ot
