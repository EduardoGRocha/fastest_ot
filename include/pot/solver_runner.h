// fastestOT integration wrapper for the Python Optimal Transport solver.
// Upstream: https://github.com/PythonOT/POT

#pragma once

#include <limits>
#include <stdexcept>
#include <vector>

#include "../utils/mapped_buffer.h"
#include "pot/full_bipartitegraph.h"
#include "pot/network_simplex_simple.h"

namespace lemon {

static constexpr int UNLIMITED_ITERATIONS{0};

namespace detail {
/**
 * @brief Common solver execution logic templated by node and arc types.
 *
 * Works directly with raw pointers to avoid unnecessary copies of data.
 * This is especially important for memory-mapped buffers.
 */
template <typename NodeT, typename ArcT>
double _runSolver(size_t n, size_t m, int64_t num_arcs, const double* sources,
                  const double* targets, const double* costs, int max_iters) {
  using Graph = FullBipartiteDigraph;
  using Simplex = NetworkSimplexSimple<Graph, double, double, NodeT, ArcT>;

  Graph graph(n, m);
  Simplex net(graph, n + m, static_cast<ArcT>(num_arcs), max_iters);

  std::vector<double> targets_neg(m);
  for (int i = 0; i < m; ++i) {
    targets_neg[i] = -targets[i];
  }

  net.supplyMap(sources, n, targets_neg.data(), m);
  net.setDenseCostMatrix(costs, m);

  int ret = net.run();
  if (ret != net.OPTIMAL) {
    std::string error_msg;
    switch (ret) {
      case net.INFEASIBLE:
        error_msg = "LEMON Solver returned INFEASIBLE";
        break;
      case net.UNBOUNDED:
        error_msg = "LEMON Solver returned UNBOUNDED";
        break;
      case net.MAX_ITER_REACHED:
        error_msg = "LEMON Solver reached max iterations";
        break;
      default:
        error_msg =
            "LEMON Solver returned unknown status: " + std::to_string(ret);
    }
    throw std::runtime_error(error_msg);
  }

  double total_cost = 0.0;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < m; ++j) {
      auto arc = graph.arc(i, n + j);
      if (graph.isValidArc(arc)) {
        double flow = net.flow(arc);
        if (flow != 0) {
          total_cost += flow * costs[static_cast<int64_t>(i) * m + j];
        }
      }
    }
  }
  return total_cost;
}
}  // namespace detail

/**
 * @brief Solve an optimal transport problem using raw pointers.
 *
 * This is the core implementation that accepts raw pointers and sizes.
 * Automatically selects appropriate node and arc types based on problem size.
 * Works directly with pointers to avoid unnecessary copies.
 *
 * @param n Number of source nodes
 * @param m Number of target nodes
 * @param sources Pointer to source supplies array (size: n)
 * @param targets Pointer to target demands array (size: m)
 * @param costs Pointer to cost matrix in row-major order (size: n * m)
 * @param max_iters Maximum iterations for the solver (0 = unlimited)
 * @return The total optimal transport cost computed by LEMON
 * @throw std::invalid_argument if problem size cannot fit in available types
 */
inline double solve_ot_pot(size_t n, size_t m, const double* sources,
                           const double* targets, const double* costs,
                           int max_iters) {
  auto num_nodes = n + m;
  auto num_arcs = n * m;

  auto required_node_count = num_nodes + 2;
  auto required_arc_count = num_arcs + 2 * required_node_count;

  // Try short int (16-bit) nodes with int (32-bit) arcs first
  if (required_node_count <= std::numeric_limits<short int>::max() &&
      required_arc_count <= std::numeric_limits<int>::max()) {
    return detail::_runSolver<short int, int>(n, m, num_arcs, sources, targets,
                                              costs, max_iters);
  }

  // Fallback: int (32-bit) nodes with long (64-bit) arcs
  if (required_node_count <= std::numeric_limits<int>::max() &&
      required_arc_count <= std::numeric_limits<long>::max()) {
    return detail::_runSolver<int, long>(n, m, num_arcs, sources, targets,
                                         costs, max_iters);
  }

  // Problem size is too large for available types
  throw std::invalid_argument("Problem size too large: n=" + std::to_string(n) +
                              ", m=" + std::to_string(m) +
                              " (num_nodes=" + std::to_string(num_nodes) +
                              ", num_arcs=" + std::to_string(num_arcs) + ")");
}

/**
 * @brief Solve an optimal transport problem using std::vector references.
 *
 * This overload accepts vectors for backward compatibility.
 * Delegates to the pointer-based implementation.
 *
 * @param sources Source supplies (must sum to targets sum)
 * @param targets Target demands (must sum to sources sum)
 * @param costs Cost matrix in row-major order (size: sources.size() *
 * targets.size())
 * @param max_iters Maximum iterations for the solver (0 = UNLIMITED)
 * @return The total optimal transport cost computed by LEMON
 * @throw std::invalid_argument if problem size cannot fit in available types
 */
inline double solve_ot_pot(const std::vector<double>& sources,
                           const std::vector<double>& targets,
                           const std::vector<double>& costs,
                           int max_iters = UNLIMITED_ITERATIONS) {
  return solve_ot_pot(sources.size(), targets.size(), sources.data(),
                      targets.data(), costs.data(), max_iters);
}

/**
 * @brief Solve an optimal transport problem using MappedBuffer.
 *
 * This overload accepts MappedBuffer objects directly, avoiding unnecessary
 * copies. Delegates to the pointer-based implementation.
 *
 * @param sources MappedBuffer of source supplie
 * @param targets MappedBuffer of target demands
 * @param costs MappedBuffer of cost matrix in row-major order
 * @param max_iters Maximum iterations for the solver (0 = UNLIMITED)
 * @return The total optimal transport cost computed by LEMON
 * @throw std::invalid_argument if problem size cannot fit in available types
 */
inline double solve_ot_pot(const MappedBuffer<double>& sources,
                           const MappedBuffer<double>& targets,
                           const MappedBuffer<double>& costs,
                           int max_iters = UNLIMITED_ITERATIONS) {
  return solve_ot_pot(sources.count, targets.count, sources.data, targets.data,
                      costs.data, max_iters);
}

}  // namespace lemon
