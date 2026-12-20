#pragma once

#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../utils/mapped_buffer.h"
#include "fastest_ot/cost_provider.h"
#include "fastest_ot/costs.h"
#include "fastest_ot/dense_network_simplex.h"
#include "fastest_ot/full_bipartitegraph.h"

namespace fastest_ot {

static constexpr int UNLIMITED_ITERATIONS{0};

/// Metric selector for the coordinate-based lazy solve overloads.
enum class Metric { kEuclidean, kL1, kSquaredEuclidean };

namespace detail {

// Validate arithmetic before selecting narrow index types or reading buffers.
inline uint64_t _checkedArcCount(size_t n, size_t m) {
  const uint64_t limit = std::numeric_limits<uint32_t>::max();
  if (!n || !m) {
    throw std::invalid_argument("source and target counts must be positive");
  }
  if (n > limit || m > limit || uint64_t(n) + m + 2 > limit) {
    throw std::invalid_argument("too many source and target nodes");
  }
  const uint64_t arcs = uint64_t(n) * m;
  const uint64_t reserved = 2 * (uint64_t(n) + m + 2);
  if (arcs > std::numeric_limits<uint64_t>::max() - reserved) {
    throw std::invalid_argument("problem dimensions overflow arc count");
  }
  return arcs;
}

/// Run the solver with the selected node and arc index types.
template <typename NodeT, typename ArcT>
double _runSolver(const double* sources, const double* targets,
                  CostProvider provider, int maxIters) {
  using Graph = FullBipartiteDigraph<NodeT, ArcT>;
  using Simplex = DenseNetworkSimplex<Graph, double, double, NodeT, ArcT>;

  const auto n = provider.numSources();
  const auto m = provider.numTargets();
  Graph graph(n, m);

  // Negate targets: the solver expects negative supply values for demand nodes.
  std::vector<double> targetsNeg(m);
  for (size_t i = 0; i < m; ++i) targetsNeg[i] = -targets[i];

  Simplex net(graph, sources, targetsNeg.data(), std::move(provider));

  int ret = net.run(static_cast<uint64_t>(maxIters));
  if (ret != net.OPTIMAL) {
    std::string errorMsg;
    switch (ret) {
      case net.INFEASIBLE:
        errorMsg = "fastest_ot Solver returned INFEASIBLE";
        break;
      case net.UNBOUNDED:
        errorMsg = "fastest_ot Solver returned UNBOUNDED";
        break;
      case net.MAX_ITER_REACHED:
        errorMsg = "fastest_ot Solver reached max iterations";
        break;
      default:
        errorMsg =
            "fastest_ot Solver returned unknown status: " + std::to_string(ret);
    }
    throw std::runtime_error(errorMsg);
  }

  return net.totalCost();
}

/**
 * @brief Select the smallest NodeT/ArcT types that fit the problem and invoke
 * _runSolver.
 */
inline double _dispatchSolver(const double* sources, const double* targets,
                              CostProvider provider, int maxIters) {
  const auto n = provider.numSources();
  const auto m = provider.numTargets();
  const auto numNodes = n + m;
  const auto numArcs = _checkedArcCount(n, m);
  if (!sources || !targets) {
    throw std::invalid_argument("source and target buffers must not be null");
  }
  if (maxIters < 0) {
    throw std::invalid_argument("maxIters must be nonnegative (0 means unlimited)");
  }
  // +2 for artificial nodes and reserved INVALID value
  const auto requiredNodeCount = numNodes + 2;
  const auto requiredArcCount = numArcs + 2 * requiredNodeCount;

  // uint16_t nodes / uint32_t arcs (small problems)
  if (requiredNodeCount <= std::numeric_limits<uint16_t>::max() &&
      requiredArcCount <= std::numeric_limits<uint32_t>::max()) {
    return _runSolver<uint16_t, uint32_t>(sources, targets,
                                          std::move(provider), maxIters);
  }
  // uint32_t nodes / uint32_t arcs (medium problems)
  if (requiredNodeCount <= std::numeric_limits<uint32_t>::max() &&
      requiredArcCount <= std::numeric_limits<uint32_t>::max()) {
    return _runSolver<uint32_t, uint32_t>(sources, targets,
                                          std::move(provider), maxIters);
  }
  // uint32_t nodes / uint64_t arcs (large problems)
  if (requiredNodeCount <= std::numeric_limits<uint32_t>::max() &&
      requiredArcCount <= std::numeric_limits<uint64_t>::max()) {
    return _runSolver<uint32_t, uint64_t>(sources, targets,
                                          std::move(provider), maxIters);
  }
  throw std::invalid_argument("Problem size too large: n=" + std::to_string(n) +
                              ", m=" + std::to_string(m) +
                              " (numNodes=" + std::to_string(numNodes) +
                              ", numArcs=" + std::to_string(numArcs) + ")");
}

}  // namespace detail

// ============================================================================
// Eager API — pre-computed cost matrix
// ============================================================================

/**
 * @brief Solve an OT problem with a pre-computed row-major cost matrix.
 *
 * @param n        Number of source nodes
 * @param m        Number of target nodes
 * @param sources  Source supplies (size: n)
 * @param targets  Target demands (size: m)
 * @param costs    Row-major cost matrix (size: n * m)
 * @param maxIters Maximum iterations (0 = unlimited)
 */
inline double solve_ot_fastest(size_t n, size_t m, const double* sources,
                               const double* targets, const double* costs,
                               int maxIters = UNLIMITED_ITERATIONS) {
  return detail::_dispatchSolver(sources, targets,
                                 CostProvider::FromMatrix(costs, n, m),
                                 maxIters);
}

/// Vector overload — delegates to the pointer-based implementation.
inline double solve_ot_fastest(const std::vector<double>& sources,
                               const std::vector<double>& targets,
                               const std::vector<double>& costs,
                               int maxIters = UNLIMITED_ITERATIONS) {
  if (costs.size() != detail::_checkedArcCount(sources.size(), targets.size())) {
    throw std::invalid_argument("cost count must equal source count times target count");
  }
  return solve_ot_fastest(sources.size(), targets.size(), sources.data(),
                          targets.data(), costs.data(), maxIters);
}

/// MappedBuffer overload — delegates to the pointer-based implementation.
inline double solve_ot_fastest(const MappedBuffer<double>& sources,
                               const MappedBuffer<double>& targets,
                               const MappedBuffer<double>& costs,
                               int maxIters = UNLIMITED_ITERATIONS) {
  if (costs.count != detail::_checkedArcCount(sources.count, targets.count)) {
    throw std::invalid_argument("cost count must equal source count times target count");
  }
  return solve_ot_fastest(sources.count, targets.count, sources.data,
                          targets.data, costs.data, maxIters);
}

// ============================================================================
// Lazy API — CostKernel
// ============================================================================

/**
 * @brief Solve an OT problem using a pre-constructed CostKernel.
 *
 * This is the lowest-level lazy entry point. Use it when you have already
 * built a kernel — EuclideanKernel, L1Kernel, SquaredEuclideanKernel,
 * CallbackKernel, or any user subclass of CostKernel.
 *
 * @param n        Number of source nodes
 * @param m        Number of target nodes
 * @param sources  Source supplies (size: n)
 * @param targets  Target demands (size: m)
 * @param kernel   Pre-constructed cost kernel (shared ownership)
 * @param maxIters Maximum iterations (0 = unlimited)
 */
inline double solve_ot_fastest_lazy(size_t n, size_t m, const double* sources,
                                    const double* targets,
                                    std::shared_ptr<CostKernel> kernel,
                                    int maxIters = UNLIMITED_ITERATIONS) {
  return detail::_dispatchSolver(
      sources, targets, CostProvider::FromKernel(std::move(kernel), n, m),
      maxIters);
}

/**
 * @brief Solve an OT problem from AoS coordinate arrays using a built-in
 * metric.
 *
 * Constructs the appropriate PointCloudKernel internally; the AoS→SoA
 * deinterleave is performed inside the kernel constructor.
 *
 * @param n             Number of source nodes
 * @param m             Number of target nodes
 * @param sources       Source supplies (size: n)
 * @param targets       Target demands (size: m)
 * @param sourceCoords  AoS source coordinates, size: n * numDims
 * @param targetCoords  AoS target coordinates, size: m * numDims
 * @param numDims       Number of coordinate dimensions (default: 2)
 * @param metric        Distance metric (default: Euclidean)
 * @param maxIters      Maximum iterations (0 = unlimited)
 */
inline double solve_ot_fastest_lazy(
    size_t n, size_t m, const double* sources, const double* targets,
    const double* sourceCoords, const double* targetCoords, size_t numDims = 2,
    Metric metric = Metric::kEuclidean, int maxIters = UNLIMITED_ITERATIONS) {
  detail::_checkedArcCount(n, m);
  if (!sourceCoords || !targetCoords || numDims == 0) {
    throw std::invalid_argument("coordinate buffers and dimension count must be nonempty");
  }
  std::shared_ptr<CostKernel> kernel;
  switch (metric) {
    case Metric::kL1:
      kernel =
          std::make_shared<L1Kernel>(sourceCoords, n, targetCoords, m, numDims);
      break;
    case Metric::kSquaredEuclidean:
      kernel = std::make_shared<SquaredEuclideanKernel>(
          sourceCoords, n, targetCoords, m, numDims);
      break;
    case Metric::kEuclidean:
    default:
      kernel = std::make_shared<EuclideanKernel>(sourceCoords, n, targetCoords,
                                                 m, numDims);
      break;
  }
  return solve_ot_fastest_lazy(n, m, sources, targets, std::move(kernel),
                               maxIters);
}

/// Vector overload for coordinate-based lazy solving.
inline double solve_ot_fastest_lazy(const std::vector<double>& sources,
                                    const std::vector<double>& targets,
                                    const std::vector<double>& sourceCoords,
                                    const std::vector<double>& targetCoords,
                                    size_t numDims = 2,
                                    Metric metric = Metric::kEuclidean,
                                    int maxIters = UNLIMITED_ITERATIONS) {
  detail::_checkedArcCount(sources.size(), targets.size());
  if (numDims == 0 ||
      numDims > std::numeric_limits<size_t>::max() / sources.size() ||
      numDims > std::numeric_limits<size_t>::max() / targets.size() ||
      sourceCoords.size() != sources.size() * numDims ||
      targetCoords.size() != targets.size() * numDims) {
    throw std::invalid_argument("coordinate lengths must match weights and dimension count");
  }
  return solve_ot_fastest_lazy(sources.size(), targets.size(), sources.data(),
                               targets.data(), sourceCoords.data(),
                               targetCoords.data(), numDims, metric, maxIters);
}

/// MappedBuffer overload for coordinate-based lazy solving.
inline double solve_ot_fastest_lazy(const MappedBuffer<double>& sources,
                                    const MappedBuffer<double>& targets,
                                    const MappedBuffer<double>& sourceCoords,
                                    const MappedBuffer<double>& targetCoords,
                                    size_t numDims = 2,
                                    Metric metric = Metric::kEuclidean,
                                    int maxIters = UNLIMITED_ITERATIONS) {
  return solve_ot_fastest_lazy(sources.count, targets.count, sources.data,
                               targets.data, sourceCoords.data,
                               targetCoords.data, numDims, metric, maxIters);
}

}  // namespace fastest_ot
