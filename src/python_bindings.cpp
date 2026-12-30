/*
 * Python bindings for fastest_ot using nanobind
 * Exposes DenseNetworkSimplex solver and supporting types
 * Uses type dispatching to handle various problem sizes
 */

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "fastest_ot/costs.h"
#include "fastest_ot/dense_network_simplex.h"
#include "fastest_ot/full_bipartitegraph.h"

namespace nb = nanobind;
using namespace nb::literals;
using namespace fastest_ot;

using Coordinates = nb::ndarray<const double, nb::shape<-1, -1>, nb::c_contig>;

// Shared base for pre-built and native callback cost kernels.
class PythonCostKernel {
 public:
  explicit PythonCostKernel(std::shared_ptr<CostKernel> kernel)
      : kernel_(std::move(kernel)) {}

  PythonCostKernel(std::shared_ptr<CostKernel> kernel, size_t numSources,
                   size_t numTargets)
      : kernel_(std::move(kernel)),
        expectedDims_(std::pair{numSources, numTargets}) {}

  virtual ~PythonCostKernel() = default;

  std::shared_ptr<CostKernel> kernel() const { return kernel_; }
  std::optional<std::pair<size_t, size_t>> expectedDimensions() const {
    return expectedDims_;
  }

 private:
  std::shared_ptr<CostKernel> kernel_;
  std::optional<std::pair<size_t, size_t>> expectedDims_;
};

// Own Python references outside the native kernel. They are only touched with
// the GIL held; native workers only access CallbackKernel and user_data.
class PythonNativeCostKernel : public PythonCostKernel {
 public:
  PythonNativeCostKernel(uintptr_t address, std::optional<double> maxCost,
                         uintptr_t userData, nb::object owners)
      : PythonCostKernel(std::make_shared<CallbackKernel>(
            reinterpret_cast<CallbackKernel::SliceFn>(address),
            reinterpret_cast<void*>(userData), maxCost)),
        owners_(std::move(owners)) {}

 private:
  nb::object owners_;
};

static Metric _parseMetric(std::string_view metric) {
  if (metric == "euclidean") return Metric::kEuclidean;
  if (metric == "squared_euclidean") return Metric::kSquaredEuclidean;
  if (metric == "l1") return Metric::kL1;
  throw std::invalid_argument(
      "metric must be 'euclidean', 'squared_euclidean', or 'l1'");
}

static PythonCostKernel _buildCostKernel(Coordinates srcCoords,
                                         Coordinates tgtCoords,
                                         std::string_view metric) {
  const size_t numSources = srcCoords.shape(0);
  const size_t numTargets = tgtCoords.shape(0);
  const size_t numDims = srcCoords.shape(1);
  if (numSources == 0 || numTargets == 0) {
    throw std::invalid_argument("source and target counts must be positive");
  }
  if (numDims == 0 || tgtCoords.shape(1) != numDims) {
    throw std::invalid_argument(
        "source and target coordinate dimensions must match and be positive");
  }

  const auto selectedMetric = _parseMetric(metric);
  nb::gil_scoped_release release;
  const auto isFinite = [](double coordinate) {
    return std::isfinite(coordinate);
  };
  if (!std::all_of(srcCoords.data(), srcCoords.data() + srcCoords.size(),
                   isFinite) ||
      !std::all_of(tgtCoords.data(), tgtCoords.data() + tgtCoords.size(),
                   isFinite)) {
    throw std::invalid_argument("coordinates must be finite");
  }
  auto kernel = detail::makePointCloudCostKernel(
      selectedMetric, srcCoords.data(), numSources, tgtCoords.data(),
      numTargets, numDims);
  return PythonCostKernel(std::move(kernel), numSources, numTargets);
}

// Base class for polymorphic solver handling
class PythonSolverBase {
 public:
  virtual ~PythonSolverBase() = default;
  virtual int run(uint64_t maxIterations) = 0;
  virtual int status() const = 0;
  virtual double flow(int64_t srcIdx, int64_t tgtIdx) const = 0;
  virtual void copyPotentialsTo(
      nb::ndarray<double, nb::shape<-1>, nb::c_contig> output) = 0;
  virtual nb::tuple flowMatrix() const = 0;
  virtual std::vector<double> potentials() const = 0;
  virtual uint64_t pivotCount() const = 0;
  virtual double objectiveValue() const = 0;
  virtual int numSources() const = 0;
  virtual int numTargets() const = 0;
};

// Template implementation for specific node/arc types
template <typename NodeT, typename ArcT>
class PythonSolverImpl : public PythonSolverBase {
 private:
  using Graph = FullBipartiteDigraph<NodeT, ArcT>;
  using Solver = DenseNetworkSimplex<Graph, double, double, NodeT, ArcT>;

  int numSources_;
  int numTargets_;
  typename Solver::ProblemType lastStatus_;
  std::unique_ptr<Solver> solver_;

 public:
  PythonSolverImpl(int numSources, int numTargets, const double* sources,
                   const double* targets, CostProvider provider, SolverOptions options)
      : numSources_(numSources),
        numTargets_(numTargets),
        lastStatus_(Solver::MAX_ITER_REACHED) {
    Graph graph(static_cast<NodeT>(numSources), static_cast<NodeT>(numTargets));
    solver_ = std::make_unique<Solver>(graph, sources, targets,
                                       std::move(provider), options);
  }

  int run(uint64_t maxIterations) override {
    lastStatus_ = solver_->run(maxIterations);
    return static_cast<int>(lastStatus_);
  }

  int status() const override { return static_cast<int>(lastStatus_); }

  double flow(int64_t srcIdx, int64_t tgtIdx) const override {
    if (srcIdx < 0 || srcIdx >= numSources_ || tgtIdx < 0 ||
        tgtIdx >= numTargets_) {
      throw std::out_of_range("source or target index out of range");
    }
    const auto arc = static_cast<uint64_t>(srcIdx) * numTargets_ + tgtIdx;
    return solver_->flow(static_cast<ArcT>(arc));
  }

  void copyPotentialsTo(
      nb::ndarray<double, nb::shape<-1>, nb::c_contig> output) override {
    int64_t numNodes = static_cast<int64_t>(numSources_) + numTargets_;
    if (static_cast<int64_t>(output.shape(0)) != numNodes) {
      throw std::invalid_argument("output array size must be n1 + n2 = " +
                                  std::to_string(numNodes));
    }
    for (int64_t i = 0; i < numNodes; ++i) {
      output.data()[i] = solver_->potential(static_cast<NodeT>(i));
    }
  }

  nb::tuple flowMatrix() const override {
    size_t nonzeros = 0;
    solver_->forEachNonzeroFlow([&](ArcT, double) { ++nonzeros; });
    const auto numpy = nb::module_::import_("numpy");
    auto rows = numpy.attr("empty")(nonzeros, numpy.attr("intp"));
    auto cols = numpy.attr("empty")(nonzeros, numpy.attr("intp"));
    auto values = numpy.attr("empty")(nonzeros, numpy.attr("float64"));
    using IndexArray = nb::ndarray<std::intptr_t, nb::shape<-1>, nb::c_contig>;
    using FlowArray = nb::ndarray<double, nb::shape<-1>, nb::c_contig>;
    auto rowIndices = nb::cast<IndexArray>(rows);
    auto colIndices = nb::cast<IndexArray>(cols);
    auto flowValues = nb::cast<FlowArray>(values);
    size_t i = 0;
    solver_->forEachNonzeroFlow([&](ArcT arc, double value) {
      const auto [srcIdx, tgtIdx] =
          detail::denseArcCoordinates(arc, numTargets_);
      rowIndices.data()[i] = srcIdx;
      colIndices.data()[i] = tgtIdx;
      flowValues.data()[i] = value;
      ++i;
    });
    return nb::make_tuple(rows, cols, values,
                          nb::make_tuple(numSources_, numTargets_));
  }

  std::vector<double> potentials() const override {
    int64_t numNodes = static_cast<int64_t>(numSources_) + numTargets_;
    std::vector<double> result(numNodes);
    for (int64_t i = 0; i < numNodes; ++i) {
      result[i] = solver_->potential(static_cast<NodeT>(i));
    }
    return result;
  }

  uint64_t pivotCount() const override { return solver_->pivotCount(); }
  double objectiveValue() const override { return solver_->totalCost(); }

  int numSources() const override { return numSources_; }
  int numTargets() const override { return numTargets_; }
};

// Wrapper class to handle Python solver interface with type dispatching
class PythonSolver {
 private:
  using Vector = nb::ndarray<double, nb::shape<-1>, nb::c_contig>;
  using Matrix = nb::ndarray<double, nb::shape<-1, -1>, nb::c_contig>;

  // Retain array owners, including any converted inputs. Destroy impl_ first.
  Vector sources_;
  Vector targets_;
  Matrix costs_;
  mutable std::mutex mutex_;
  std::unique_ptr<PythonSolverBase> impl_;

  std::unique_lock<std::mutex> _lock() const {
    std::unique_lock lock(mutex_, std::try_to_lock);
    if (!lock.owns_lock()) {
      throw std::runtime_error("solver is already in use by another thread");
    }
    return lock;
  }

  std::pair<int, int> _dimensions() const {
    const auto sourceCount = sources_.shape(0);
    const auto targetCount = targets_.shape(0);
    constexpr auto maxInt = std::numeric_limits<int>::max();
    if (sourceCount == 0 || targetCount == 0) {
      throw std::invalid_argument("source and target counts must be positive");
    }
    if (sourceCount >= static_cast<size_t>(maxInt) ||
        targetCount >= static_cast<size_t>(maxInt)) {
      throw std::overflow_error("problem dimensions exceed supported limits");
    }
    return {static_cast<int>(sourceCount), static_cast<int>(targetCount)};
  }

  void _initialize(int numSources, int numTargets, CostProvider provider, SolverOptions options) {
    const uint64_t numNodes = static_cast<uint64_t>(numSources) + numTargets;
    const uint64_t numArcs = static_cast<uint64_t>(numSources) * numTargets;
    const uint64_t requiredNodeCount = numNodes + 2;
    const uint64_t requiredArcCount = numArcs + 2 * requiredNodeCount;
    if (numNodes >= static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
        numNodes > std::numeric_limits<uint32_t>::max() / 2 ||
        (!provider.needsScratch() &&
         numArcs > std::numeric_limits<std::ptrdiff_t>::max() / sizeof(double))) {
      throw std::overflow_error("problem dimensions exceed supported limits");
    }
    if (requiredNodeCount <= std::numeric_limits<uint16_t>::max() &&
        requiredArcCount <= std::numeric_limits<uint32_t>::max()) {
      impl_ = std::make_unique<PythonSolverImpl<uint16_t, uint32_t>>(
          numSources, numTargets, sources_.data(), targets_.data(),
          std::move(provider), options);
    } else if (requiredArcCount <= std::numeric_limits<uint32_t>::max()) {
      impl_ = std::make_unique<PythonSolverImpl<uint32_t, uint32_t>>(
          numSources, numTargets, sources_.data(), targets_.data(),
          std::move(provider), options);
    } else {
      impl_ = std::make_unique<PythonSolverImpl<uint32_t, uint64_t>>(
          numSources, numTargets, sources_.data(), targets_.data(),
          std::move(provider), options);
    }
  }

 public:
  PythonSolver(Vector sources, Vector targets, Matrix costs,
               bool shiftSmallerSide, bool earlyExitZeroFlow,
               std::optional<uint32_t> sparsePricingMultiplier)
      : sources_(sources), targets_(targets), costs_(costs) {
    const auto [numSources, numTargets] = _dimensions();
    if (costs.shape(0) != static_cast<size_t>(numSources) ||
        costs.shape(1) != static_cast<size_t>(numTargets)) {
      throw std::invalid_argument("costs shape must match the source and target counts");
    }
    nb::gil_scoped_release release;
    _initialize(
        numSources, numTargets,
        CostProvider::FromMatrix(costs_.data(), numSources, numTargets),
        {shiftSmallerSide, earlyExitZeroFlow, sparsePricingMultiplier});
  }

  PythonSolver(Vector sources, Vector targets, const PythonCostKernel& kernel,
               bool shiftSmallerSide, bool earlyExitZeroFlow,
               std::optional<uint32_t> sparsePricingMultiplier)
      : sources_(sources), targets_(targets) {
    const auto [numSources, numTargets] = _dimensions();
    if (const auto expected = kernel.expectedDimensions()) {
      if (expected->first != static_cast<size_t>(numSources) ||
          expected->second != static_cast<size_t>(numTargets)) {
        throw std::invalid_argument(
            "kernel dimensions must match the source and target counts");
      }
    }
    auto nativeKernel = kernel.kernel();
    nb::gil_scoped_release release;
    _initialize(numSources, numTargets,
                CostProvider::FromKernel(std::move(nativeKernel), numSources,
                                         numTargets),
                {shiftSmallerSide, earlyExitZeroFlow, sparsePricingMultiplier});
  }

  int run(uint64_t maxIterations = 0) {
    auto lock = _lock();
    return impl_->run(maxIterations);
  }
  int status() const {
    auto lock = _lock();
    return impl_->status();
  }
  double flow(int64_t srcIdx, int64_t tgtIdx) const {
    auto lock = _lock();
    return impl_->flow(srcIdx, tgtIdx);
  }
  void copyPotentialsTo(
      nb::ndarray<double, nb::shape<-1>, nb::c_contig> output) {
    auto lock = _lock();
    impl_->copyPotentialsTo(output);
  }
  nb::tuple flowMatrix() const {
    auto lock = _lock();
    return impl_->flowMatrix();
  }
  std::vector<double> potentials() const {
    auto lock = _lock();
    return impl_->potentials();
  }
  uint64_t pivotCount() const {
    auto lock = _lock();
    return impl_->pivotCount();
  }
  double objectiveValue() const {
    auto lock = _lock();
    return impl_->objectiveValue();
  }
  int numSources() const {
    auto lock = _lock();
    return impl_->numSources();
  }
  int numTargets() const {
    auto lock = _lock();
    return impl_->numTargets();
  }
};

// Problem type enum binding
NB_MODULE(_fastest_ot, m) {
  m.doc() = "The fastest exact network simplex solver for optimal transport";

  // Enum for problem types (using the default solver type for enum values)
  using DefaultGraph = FullBipartiteDigraph<uint16_t, uint32_t>;
  using DefaultSolver = DenseNetworkSimplex<DefaultGraph, double, double, uint16_t, uint32_t>;

  nb::enum_<DefaultSolver::ProblemType>(m, "ProblemType")
      .value("INFEASIBLE", DefaultSolver::INFEASIBLE)
      .value("OPTIMAL", DefaultSolver::OPTIMAL)
      .value("UNBOUNDED", DefaultSolver::UNBOUNDED)
      .value("MAX_ITER_REACHED", DefaultSolver::MAX_ITER_REACHED);

  nb::class_<PythonCostKernel>(m, "_CostKernel");

  nb::class_<PythonNativeCostKernel, PythonCostKernel>(m, "_NativeCostKernel")
      .def(nb::init<uintptr_t, std::optional<double>, uintptr_t, nb::object>(),
           "address"_a, "max_cost"_a.none(), "user_data"_a = 0,
           "owners"_a = nb::tuple());

  using Indices = nb::ndarray<const int64_t, nb::shape<-1>, nb::c_contig>;
  using Values = nb::ndarray<const double, nb::shape<-1>, nb::c_contig>;
  m.def("_build_csr_kernel", [](size_t rows, size_t cols, Indices offsets,
                                Indices indices, Values values) {
    nb::gil_scoped_release release;
    auto kernel = std::make_shared<SparseCostKernel>(
        rows, cols, std::span(offsets.data(), offsets.size()),
        std::span(indices.data(), indices.size()),
        std::span(values.data(), values.size()));
    return PythonCostKernel(std::move(kernel), rows, cols);
  });

  m.def("build_cost_kernel", &_buildCostKernel, "source_coords"_a,
        "target_coords"_a, "metric"_a = "euclidean",
        R"pbdoc(
          Build a reusable point-cloud cost kernel from coordinates.

          Each row is a point in a shared positive coordinate dimension. The
          metric is "euclidean", "squared_euclidean", or "l1". Coordinates are
          copied into the kernel's internal layout.
        )pbdoc");

  // Main solver class
  nb::class_<PythonSolver>(m, "DenseNetworkSimplex")
      .def(nb::init<nb::ndarray<double, nb::shape<-1>, nb::c_contig>,
                    nb::ndarray<double, nb::shape<-1>, nb::c_contig>,
                    nb::ndarray<double, nb::shape<-1, -1>, nb::c_contig>, bool, bool,
                    std::optional<uint32_t>>(),
           "sources"_a, "targets"_a, "costs"_a,
           nb::kw_only(), "shift_smaller_side"_a = false,
           "early_exit_zero_flow"_a = false, "sparse_pricing_multiplier"_a = nb::none(),
           R"pbdoc(
             Create a solver with dimensions inferred from the supply and demand arrays.

             Args:
                 sources: One-dimensional array of nonnegative supplies.
                 targets: One-dimensional array of nonpositive demands.
                 costs: Row-major matrix of shape (len(sources), len(targets)).
                 shift_smaller_side: Shift the complement for eligible large subtrees.
                     Floating-point rounding can change the pivot sequence.
                 early_exit_zero_flow: Cache cycle paths and stop the ordered
                     leaving-arc scan at the first eligible zero.
           )pbdoc")
      .def(nb::init<nb::ndarray<double, nb::shape<-1>, nb::c_contig>,
                    nb::ndarray<double, nb::shape<-1>, nb::c_contig>,
                    const PythonCostKernel&, bool, bool,
                    std::optional<uint32_t>>(),
           "sources"_a, "targets"_a, "kernel"_a, nb::keep_alive<1, 4>(),
           nb::kw_only(), "shift_smaller_side"_a = false,
           "early_exit_zero_flow"_a = false, "sparse_pricing_multiplier"_a = nb::none(),
           R"pbdoc(
             Create a lazy solver using a pre-built cost kernel.

             For CSR costs, sparse_pricing_multiplier scales the combined
             target number of stored arcs checked before accepting a candidate.
             The default is 4 in parallel and 1 on a single thread.

             Optional pivot arguments:

                 shift_smaller_side: Shift the complement for eligible large subtrees.
                     Floating-point rounding can change the pivot sequence.
                 early_exit_zero_flow: Cache cycle paths and stop the ordered
                     leaving-arc scan at the first eligible zero.
           )pbdoc")
      .def("run", &PythonSolver::run, "max_iters"_a = 0,
           nb::call_guard<nb::gil_scoped_release>(),
           "Run the solver. Returns ProblemType status.")
      .def("status", &PythonSolver::status,
           "Get solver status (ProblemType enum value)")
      .def("flow", &PythonSolver::flow, "src"_a, "tgt"_a,
           "Get flow from a zero-based source to a zero-based target.")
      .def("flow_matrix", &PythonSolver::flowMatrix,
           "Return (rows, cols, values, shape) with only nonzero flows.")
      .def("get_potentials_to", &PythonSolver::copyPotentialsTo, "output"_a,
           "Zero-copy: fill pre-allocated output array with potentials.")
      .def("potentials", &PythonSolver::potentials,
           "Get node potentials (allocates new array, may fail for large "
           "problems)")
      .def("pivot_count", &PythonSolver::pivotCount,
           "Successful pivots since construction, including warm start.")
      .def("objective_value", &PythonSolver::objectiveValue,
           nb::call_guard<nb::gil_scoped_release>(),
           "Get optimal objective value")
      .def("n1", &PythonSolver::numSources, "Number of source nodes")
      .def("n2", &PythonSolver::numTargets, "Number of target nodes");
}
