#pragma once

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "fastest_ot/costs.h"

namespace fs = std::filesystem;

// ============================================================================
// Project-root discovery
// ============================================================================
inline fs::path find_project_root() {
  fs::path current = fs::current_path();
  while (true) {
    if (fs::exists(current / "CMakeLists.txt") &&
        fs::exists(current / "tests" / "test_utils.h")) {
      return current;
    }
    const auto parent = current.parent_path();
    if (parent == current || parent.empty()) break;
    current = parent;
  }
  throw std::runtime_error("Run tests from the fastestOT source tree.");
}

// ============================================================================
// Metric helpers
// ============================================================================
/// Returns the file-name suffix used in expected_*.bin files.
inline std::string metric_file_suffix(fastest_ot::Metric metric) {
  switch (metric) {
    case fastest_ot::Metric::kL1:
      return "l1";
    case fastest_ot::Metric::kSquaredEuclidean:
      return "sq_euclidean";
    case fastest_ot::Metric::kEuclidean:
    default:
      return "euclidean";
  }
}

// ============================================================================
// Path helpers — new scheme: data/inst_N_M_D{d}/
// ============================================================================
/// Returns the data directory for (n, m, numDims).
/// Legacy data/inst_N_M/ directories are intentionally left untouched.
inline fs::path inst_dir_path(int n, int m, int numDims) {
  return find_project_root() / "data" /
         ("inst_" + std::to_string(n) + "_" + std::to_string(m) + "_D" +
          std::to_string(numDims));
}

// ============================================================================
// Binary I/O
// ============================================================================
inline std::vector<double> load_binary(const fs::path& filepath) {
  std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
  if (!ifs.is_open())
    throw std::runtime_error("Failed to open file: " + filepath.string());
  std::streamsize size = ifs.tellg();
  if (size < 0)
    throw std::runtime_error("Failed to get size of: " + filepath.string());
  ifs.seekg(0, std::ios::beg);
  std::vector<double> vec(static_cast<size_t>(size) / sizeof(double));
  ifs.read(reinterpret_cast<char*>(vec.data()), size);
  if (!ifs) throw std::runtime_error("Failed to read: " + filepath.string());
  return vec;
}

inline void save_binary(const std::vector<double>& vec,
                        const fs::path& filepath) {
  if (vec.empty()) {
    std::cerr << "Warning: saving empty vector to " << filepath << '\n';
    return;
  }
  if (filepath.has_parent_path())
    fs::create_directories(filepath.parent_path());
  std::ofstream ofs(filepath, std::ios::binary | std::ios::out);
  if (!ofs.is_open())
    throw std::runtime_error("Failed to open for writing: " +
                             filepath.string());
  ofs.write(reinterpret_cast<const char*>(vec.data()),
            static_cast<std::streamsize>(vec.size() * sizeof(double)));
  ofs.flush();
  ofs.close();
}

// ============================================================================
// Problem instance — coordinate-based, no cost matrix stored on disk
// ============================================================================
struct CoordProblemInstance {
  int n{};
  int m{};
  int numDims{};
  std::vector<double> sources;        ///< uniform weights, length n
  std::vector<double> targets;        ///< uniform weights, length m
  std::vector<double> source_coords;  ///< AoS layout, length n * numDims
  std::vector<double> target_coords;  ///< AoS layout, length m * numDims
};

/// Generate a new random instance and persist it to inst_N_M_D{d}/.
inline CoordProblemInstance create_coord_instance(int n, int m, int numDims,
                                                  uint64_t seed = 789465132) {
  fs::path dir = inst_dir_path(n, m, numDims);
  fs::create_directories(dir);

  std::mt19937_64 gen(seed);
  std::normal_distribution<double> dist(0.0, 1.0);

  std::vector<double> src_coords(static_cast<size_t>(n) * numDims);
  std::vector<double> tgt_coords(static_cast<size_t>(m) * numDims);
  for (auto& v : src_coords) v = dist(gen);
  for (auto& v : tgt_coords) v = dist(gen);

  std::vector<double> sources(n, 1.0 / n);
  std::vector<double> targets(m, 1.0 / m);

  save_binary(sources, dir / "sources.bin");
  save_binary(targets, dir / "targets.bin");
  save_binary(src_coords, dir / "source_coords.bin");
  save_binary(tgt_coords, dir / "target_coords.bin");

  std::cout << "Created instance inst_" << n << "_" << m << "_D" << numDims
            << '\n';
  return {n,
          m,
          numDims,
          std::move(sources),
          std::move(targets),
          std::move(src_coords),
          std::move(tgt_coords)};
}

/// Load an existing instance; auto-creates it when any file is missing.
inline CoordProblemInstance load_coord_instance(int n, int m, int numDims) {
  fs::path dir = inst_dir_path(n, m, numDims);
  bool complete = fs::exists(dir / "sources.bin") &&
                  fs::exists(dir / "targets.bin") &&
                  fs::exists(dir / "source_coords.bin") &&
                  fs::exists(dir / "target_coords.bin");
  if (!complete) return create_coord_instance(n, m, numDims);
  return {n,
          m,
          numDims,
          load_binary(dir / "sources.bin"),
          load_binary(dir / "targets.bin"),
          load_binary(dir / "source_coords.bin"),
          load_binary(dir / "target_coords.bin")};
}

/// Load the pre-computed expected cost for a (n, m, numDims, metric) variant.
inline double load_expected_cost(int n, int m, int numDims,
                                 fastest_ot::Metric metric) {
  fs::path expected_file = inst_dir_path(n, m, numDims) /
                           ("expected_" + metric_file_suffix(metric) + ".bin");
  if (!fs::exists(expected_file))
    throw std::runtime_error(
        "Expected result not found: " + expected_file.string() +
        "\nBuild the generate_test_data target first.");
  auto vec = load_binary(expected_file);
  if (vec.empty())
    throw std::runtime_error("Empty expected file: " + expected_file.string());
  return vec[0];
}

// ============================================================================
// On-the-fly cost matrix — used by eager tests (no disk I/O)
// ============================================================================
/// Construct a cost kernel matching the requested metric.
inline std::shared_ptr<fastest_ot::CostKernel> make_kernel(
    const double* srcCoords, size_t n, const double* tgtCoords, size_t m,
    size_t numDims, fastest_ot::Metric metric) {
  switch (metric) {
    case fastest_ot::Metric::kL1:
      return std::make_shared<fastest_ot::L1Kernel>(srcCoords, n, tgtCoords, m,
                                                    numDims);
    case fastest_ot::Metric::kSquaredEuclidean:
      return std::make_shared<fastest_ot::SquaredEuclideanKernel>(
          srcCoords, n, tgtCoords, m, numDims);
    case fastest_ot::Metric::kEuclidean:
    default:
      return std::make_shared<fastest_ot::EuclideanKernel>(
          srcCoords, n, tgtCoords, m, numDims);
  }
}

/// Compute the full n×m row-major cost matrix in memory.
/// Uses the same arithmetic as the lazy kernel so eager/lazy results compare
/// cleanly.
inline std::vector<double> compute_cost_matrix(const double* srcCoords,
                                               const double* tgtCoords,
                                               size_t n, size_t m,
                                               size_t numDims,
                                               fastest_ot::Metric metric) {
  auto kernel = make_kernel(srcCoords, n, tgtCoords, m, numDims, metric);
  std::vector<double> costs(n * m);
  for (size_t i = 0; i < n; ++i)
    kernel->computeRowSlice(i, 0, static_cast<uint64_t>(m),
                            costs.data() + i * m);
  return costs;
}

// ============================================================================
// TestVariant — complete description of one parameterized test case
// ============================================================================
struct TestVariant {
  int n{};
  int m{};
  int numDims{};
  fastest_ot::Metric metric{fastest_ot::Metric::kEuclidean};
  bool isLazy{true};

  /// Arc count below which an eager (pre-computed matrix) test is permitted.
  static constexpr int64_t kEagerMaxArcs = 1'000'000'000;

  int64_t arcCount() const { return static_cast<int64_t>(n) * m; }
  bool eagerEligible() const { return arcCount() < kEagerMaxArcs; }

  /// GTest-safe test name, e.g. "1000x5000_D2_euclidean_lazy"
  std::string name() const {
    return std::to_string(n) + "x" + std::to_string(m) + "_D" +
           std::to_string(numDims) + "_" + metric_file_suffix(metric) +
           (isLazy ? "_lazy" : "_eager");
  }
};

inline const std::vector<std::pair<int, int>> kQuickTestSizes = {
    {1000, 5000}, {5000, 5000}, {5000, 10000}, {10000, 10000}};
inline const std::vector<std::pair<int, int>> kLargeTestSizes = {
    {20000, 40000}, {20000, 100000}, {100000, 100000}, {200000, 200000}};

/// Build all (lazy + eligible-eager) variants for a set of problem sizes.
inline std::vector<TestVariant> build_variants(
    const std::vector<std::pair<int, int>>& sizes,
    // const std::vector<int>& dims = {1, 2, 3, 10},
    const std::vector<int>& dims = {2},
    const std::vector<fastest_ot::Metric>& metrics = {
        fastest_ot::Metric::kEuclidean  //
        // fastest_ot::Metric::kL1,         //
        // fastest_ot::Metric::kSquaredEuclidean //
    }) {
  std::vector<TestVariant> variants;
  for (auto [n, m] : sizes) {
    for (int d : dims) {
      for (auto met : metrics) {
        variants.push_back({n, m, d, met, /*isLazy=*/true});
        TestVariant eager{n, m, d, met, /*isLazy=*/false};
        if (eager.eagerEligible()) variants.push_back(eager);
      }
    }
  }
  return variants;
}

// ============================================================================
// Floating-point comparison helpers
// ============================================================================
inline bool approximately_equal(double expected, double actual,
                                double rel_tol = 1e-6, double abs_tol = 1e-9) {
  double diff = std::abs(expected - actual);
  double max_val = std::max(std::abs(expected), std::abs(actual));
  return diff <= std::max(abs_tol, rel_tol * max_val);
}

inline std::string describe_comparison(double expected, double actual,
                                       double rel_tol = 1e-6,
                                       double abs_tol = 1e-9) {
  double diff = std::abs(expected - actual);
  double max_val = std::max(std::abs(expected), std::abs(actual));
  double threshold = std::max(abs_tol, rel_tol * max_val);
  std::ostringstream oss;
  oss << std::scientific << "Expected: " << expected << ", Actual: " << actual
      << ", Diff: " << diff << ", Threshold: " << threshold
      << ", Within tolerance: " << (diff <= threshold ? "YES" : "NO");
  return oss.str();
}
