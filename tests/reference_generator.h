#pragma once

#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

#include "fastest_ot/solver_runner.h"
#include "pot/solver_runner.h"
#include "test_utils.h"

namespace fs = std::filesystem;

// ============================================================================
// Reference result generation
// ============================================================================
// Arc count threshold: use LEMON below this, fastestOT lazy at or above.
// Matches TestVariant::kEagerMaxArcs so that LEMON and the eager solver
// cross-validate exactly the same instances.
static constexpr int64_t kLemonMaxArcs = 200'000'000;

/**
 * @brief Compute and persist the expected optimal cost for one variant.
 *
 * - Skips (idempotent) if the expected_*.bin file already exists.
 * - For n*m < 200 million arcs: builds the cost matrix inline and uses LEMON.
 * - For larger instances: uses fastest_ot lazy solver.
 *
 * @param n            Number of sources
 * @param m            Number of targets
 * @param numDims      Spatial dimensionality of coordinate data
 * @param metric       Cost metric (Euclidean / L1 / SquaredEuclidean)
 * @param instance     Pre-loaded coordinate instance
 */
inline void save_expected_result(int n, int m, int numDims,
                                 fastest_ot::Metric metric,
                                 const CoordProblemInstance& instance) {
  fs::path expected_file = inst_dir_path(n, m, numDims) /
                           ("expected_" + metric_file_suffix(metric) + ".bin");

  if (fs::exists(expected_file)) {
    std::cout << "  [skip] " << expected_file.filename() << " already exists\n";
    return;
  }

  std::cout << "  Computing " << metric_file_suffix(metric) << " … ";
  std::cout.flush();

  double cost = 0.0;
  const int64_t arcCount = static_cast<int64_t>(n) * m;

  if (arcCount < kLemonMaxArcs) {
    // Small instance: compute cost matrix inline and cross-validate with LEMON.
    auto costs = compute_cost_matrix(instance.source_coords.data(),
                                     instance.target_coords.data(), n, m,
                                     numDims, metric);
    cost = lemon::solve_ot_pot(instance.sources, instance.targets, costs);
  } else {
    // Large instance: fastestOT lazy is the reference.
    cost = fastest_ot::solve_ot_fastest_lazy(
        instance.sources, instance.targets, instance.source_coords,
        instance.target_coords, static_cast<size_t>(numDims), metric);
  }

  std::ofstream ofs(expected_file, std::ios::binary);
  if (!ofs.is_open())
    throw std::runtime_error("Failed to open for writing: " +
                             expected_file.string());
  ofs.write(reinterpret_cast<const char*>(&cost), sizeof(double));
  ofs.close();

  std::cout << cost << "  →  " << expected_file.filename() << '\n';
}
