// Test-only access to native and callback kernels; not installed.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

#include "fastest_ot/costs.h"
#include "fastest_ot/dense_network_simplex.h"
#include "fastest_ot/full_bipartitegraph.h"

namespace nb = nanobind;
using Vector = nb::ndarray<double, nb::shape<-1>, nb::c_contig>;
using Points = nb::ndarray<const double, nb::shape<-1, -1>, nb::c_contig>;

class TestKernel {
 public:
  TestKernel(Points src, Points tgt)
      : owners_(nb::tuple()), n_(src.shape(0)), m_(tgt.shape(0)) {
    if (!n_ || !m_ || !src.shape(1) || src.shape(1) != tgt.shape(1)) {
      throw std::invalid_argument("nonempty matching point dimensions required");
    }
    kernel_ = std::make_shared<fastest_ot::EuclideanKernel>(
        src.data(), n_, tgt.data(), m_, src.shape(1));
  }
  TestKernel(uintptr_t address, uintptr_t context, double bound,
             uint64_t n, uint64_t m, nb::object owners)
      : owners_(std::move(owners)), n_(n), m_(m) {
    if (!n_ || !m_) throw std::invalid_argument("nonempty point sets required");
    kernel_ = std::make_shared<fastest_ot::CallbackKernel>(
        reinterpret_cast<fastest_ot::CallbackKernel::SliceFn>(address),
        reinterpret_cast<void*>(context), bound);
  }
  static TestKernel proxy(const TestKernel& original) {
    TestKernel result(reinterpret_cast<uintptr_t>(&_proxySlice),
                      reinterpret_cast<uintptr_t>(original.kernel_.get()),
                      original.bound(), original.n_, original.m_,
                      original.owners_);
    result.keep_ = original.kernel_;
    return result;
  }
  double bound() const { return kernel_->maxPossibleCost(n_, m_); }
  void fill(uint64_t row, uint64_t begin, Vector out) const {
    _validateRange(row, begin, out.shape(0));
    kernel_->computeRowSlice(row, begin, out.shape(0), out.data());
  }
  double arc(uint64_t row, uint64_t col) const {
    _validateRange(row, col, 1);
    return kernel_->computeArc(row, col);
  }
  double solve(Vector supplies, Vector demands) const {
    if (supplies.shape(0) != n_ || demands.shape(0) != m_ ||
        n_ + m_ + 2 > std::numeric_limits<uint16_t>::max() ||
        n_ * m_ + 2 * (n_ + m_ + 2) > std::numeric_limits<uint32_t>::max()) {
      throw std::invalid_argument("test helper uses small-problem index types");
    }
    using Graph = fastest_ot::FullBipartiteDigraph<uint16_t, uint32_t>;
    using Solver = fastest_ot::DenseNetworkSimplex<Graph, double, double,
                                                  uint16_t, uint32_t>;
    Solver solver(Graph(n_, m_), supplies.data(), demands.data(), kernel_);
    if (solver.run() != Solver::OPTIMAL) throw std::runtime_error("solve failed");
    return solver.totalCost();
  }

 private:
  static void _proxySlice(uint64_t row, uint64_t begin, uint64_t count,
                          double* out, void* context) {
    static_cast<fastest_ot::CostKernel*>(context)->computeRowSlice(
        row, begin, count, out);
  }
  void _validateRange(uint64_t row, uint64_t begin, uint64_t count) const {
    if (row >= n_ || begin > m_ || count > m_ - begin) {
      throw std::out_of_range("slice crosses a row boundary");
    }
  }
  nb::object owners_;
  std::shared_ptr<fastest_ot::CostKernel> keep_;
  std::shared_ptr<fastest_ot::CostKernel> kernel_;
  uint64_t n_, m_;
};

NB_MODULE(_euclidean_test, m) {
  nb::class_<TestKernel>(m, "Kernel")
      .def(nb::init<Points, Points>())
      .def(nb::init<uintptr_t, uintptr_t, double, uint64_t, uint64_t, nb::object>())
      .def_static("proxy", &TestKernel::proxy)
      .def_prop_ro("bound", &TestKernel::bound)
      .def("fill", &TestKernel::fill, nb::call_guard<nb::gil_scoped_release>())
      .def("arc", &TestKernel::arc, nb::call_guard<nb::gil_scoped_release>())
      .def("solve", &TestKernel::solve, nb::call_guard<nb::gil_scoped_release>());
  m.attr("simd_lanes") = fastest_ot::simd::DoubleLanes();
}
