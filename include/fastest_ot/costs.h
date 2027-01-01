#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <variant>
#include <vector>

#include "aligned_allocator.h"
#include "cost_callback.h"
#include "simd_kernels.h"
#include "timers.h"

namespace fastest_ot {

// A contiguous view of native SciPy CSR indices. Dispatch once per gather.
class CsrIndices {
 public:
  CsrIndices() = default;
  CsrIndices(std::span<const int32_t> values) : values_(values) {}
  CsrIndices(std::span<const int64_t> values) : values_(values) {}

  size_t size() const {
    return std::visit([](auto v) { return v.size(); }, values_);
  }
  bool empty() const { return size() == 0; }
  int64_t operator[](size_t i) const {
    return std::visit([i](auto v) -> int64_t { return v[i]; }, values_);
  }
  CsrIndices subspan(size_t start, size_t count) const {
    return std::visit(
        [&](auto v) { return CsrIndices(v.subspan(start, count)); }, values_);
  }
  size_t lowerBound(uint64_t column) const {
    return std::visit(
        [&](auto v) -> size_t {
          return std::lower_bound(v.begin(), v.end(),
                                  static_cast<int64_t>(column)) -
                 v.begin();
        },
        values_);
  }
  void gather(const double* targets, double* out) const {
    std::visit(
        [&](auto v) {
          for (size_t i = 0; i < v.size(); ++i) out[i] = targets[v[i]];
        },
        values_);
  }

 private:
  std::variant<std::span<const int32_t>, std::span<const int64_t>> values_;
};

/// Metric selector for the coordinate-based lazy solve overloads.
enum class Metric { kEuclidean, kL1, kSquaredEuclidean };

// ============================================================================
// Abstract Cost Kernel
// ============================================================================
/**
 * Abstract interface for cost computation between source and target nodes.
 *
 * Implementations are expected to compute entire row slices at once for
 * maximum efficiency. computeArc() is provided as a convenience/fallback
 * but its use is discouraged in performance-critical paths.
 */
class CostKernel {
 public:
  virtual ~CostKernel() = default;

  // Offset counts stored entries within a row. Dense columns are consecutive.
  // CSR offsets index rowColumns(). The result borrows kernel storage or
  // scratch.
  virtual const double* blockCosts(uint64_t row, uint64_t offset,
                                   uint64_t count, double* scratch) const {
    AggTimer timer(COST);
    computeRowSlice(row, offset, count, scratch);
    return scratch;
  }

  virtual bool needsScratch() const noexcept { return true; }
  virtual void checkShape(size_t, size_t) const {}
  // Empty CSR rows have no routes. Dense rows use implicit column IDs.
  virtual bool hasExplicitColumns() const noexcept { return false; }
  virtual CsrIndices rowColumns(size_t) const { return {}; }
  virtual size_t storedCount() const noexcept { return 0; }

  /**
   * Populate out[0..numCols-1] with costs from source srcIdx
   * to targets [colOffset, colOffset + numCols).
   */
  virtual void computeRowSlice(uint64_t srcIdx, uint64_t colOffset,
                               uint64_t numCols, double* out) const = 0;

  /**
   * Returns an upper bound on the maximum pairwise cost.
   * Should be O(n+m) where possible; the value is used to size artificial
   * arc costs, so returning too large a value hurts performance.
   */
  virtual double maxPossibleCost(size_t numSources,
                                 size_t numTargets) const = 0;

  /**
   * Compute the cost for a single (src, tgt) pair.
   * Discouraged in hot loops; prefer computeRowSlice.
   */
  virtual double computeArc(uint64_t src, uint64_t tgt) const = 0;
};

// Borrow a row-major matrix for the lifetime of the solve.
class DenseCost final : public CostKernel {
 public:
  DenseCost(const double* matrix, size_t rows, size_t cols)
      : matrix_(matrix), rows_(rows), cols_(cols) {
    if (!matrix || !rows || !cols)
      throw std::invalid_argument("invalid cost matrix");
    if (rows > std::numeric_limits<size_t>::max() / cols)
      throw std::invalid_argument("matrix dimensions overflow arc count");
  }

  void checkShape(size_t rows, size_t cols) const override {
    if (rows != rows_ || cols != cols_)
      throw std::invalid_argument(
          "cost dimensions must match source/target counts");
  }
  bool needsScratch() const noexcept override { return false; }
  const double* blockCosts(uint64_t row, uint64_t offset, uint64_t,
                           double*) const override {
    return matrix_ + row * cols_ + offset;
  }
  void computeRowSlice(uint64_t row, uint64_t first, uint64_t count,
                       double* out) const override {
    std::copy_n(blockCosts(row, first, count, nullptr), count, out);
  }
  double computeArc(uint64_t row, uint64_t col) const override {
    return matrix_[row * cols_ + col];
  }
  double maxPossibleCost(size_t rows, size_t cols) const override {
    checkShape(rows, cols);
    return *std::max_element(matrix_, matrix_ + rows_ * cols_);
  }

 private:
  const double* matrix_;
  size_t rows_;
  size_t cols_;
};

// ============================================================================
// PointCloudKernel — base for built-in coordinate-based kernels
// ============================================================================
/**
 * Base for coordinate-based cost kernels.
 * Accepts AoS coordinate arrays at construction and owns the AoS→SoA
 * deinterleave. SoA layout: [dim0[0..paddedN-1], dim1[0..paddedN-1], ...]
 *
 * Each dimension is zero-padded to the two-vector unroll width of the
 * selected Highway target. The kernels also handle partial final vectors.
 */
class PointCloudKernel : public CostKernel {
 protected:
  using AlignedVec = std::vector<double, AlignedAllocator<double, 64>>;

  // paddedNum* must be declared before the coord vectors so they are
  // initialised first in the constructor (C++ init order = declaration order).
  size_t numSrc_;
  size_t numTgt_;
  size_t numDims_;
  size_t paddedNumSrc_;   // stride between dimensions in srcCoords_
  size_t paddedNumTgt_;   // stride between dimensions in tgtCoords_
  AlignedVec srcCoords_;  // SoA: dim * paddedNumSrc_ + srcIdx
  AlignedVec tgtCoords_;  // SoA: dim * paddedNumTgt_ + tgtIdx

  static size_t _paddedSize(size_t n) {
    const size_t N = simd::DoubleLanes();
    const size_t block = 2 * N;
    return (n + block - 1) / block * block;
  }

  simd::PointCloudView _pointCloudView() const noexcept {
    return {srcCoords_.data(), tgtCoords_.data(), paddedNumSrc_, paddedNumTgt_,
            numDims_};
  }

  /** Deinterleave AoS coordinates into SoA with zero padding per dimension. */
  static AlignedVec _deinterleave(const double* aos, size_t n, size_t dims,
                                  size_t paddedN) {
    AlignedVec soa(dims * paddedN, 0.0);
    for (size_t i = 0; i < n; ++i)
      for (size_t d = 0; d < dims; ++d)
        soa[d * paddedN + i] = aos[i * dims + d];
    return soa;
  }

  /** Per-dimension bounding-box spans over all source and target points. */
  std::vector<double> _bbSpans(size_t numSources, size_t numTargets) const {
    std::vector<double> spans(numDims_);
    for (size_t d = 0; d < numDims_; ++d) {
      const double* srcDim = srcCoords_.data() + d * paddedNumSrc_;
      const double* tgtDim = tgtCoords_.data() + d * paddedNumTgt_;
      double minV = srcDim[0];
      double maxV = srcDim[0];
      for (size_t i = 1; i < numSources; ++i) {
        if (srcDim[i] < minV) minV = srcDim[i];
        if (srcDim[i] > maxV) maxV = srcDim[i];
      }
      for (size_t j = 0; j < numTargets; ++j) {
        if (tgtDim[j] < minV) minV = tgtDim[j];
        if (tgtDim[j] > maxV) maxV = tgtDim[j];
      }
      spans[d] = maxV - minV;
    }
    return spans;
  }

 public:
  PointCloudKernel(const double* srcAos, size_t numSrc, const double* tgtAos,
                   size_t numTgt, size_t numDims)
      : numSrc_(numSrc),
        numTgt_(numTgt),
        numDims_(numDims),
        paddedNumSrc_(_paddedSize(numSrc)),
        paddedNumTgt_(_paddedSize(numTgt)),
        srcCoords_(_deinterleave(srcAos, numSrc, numDims, paddedNumSrc_)),
        tgtCoords_(_deinterleave(tgtAos, numTgt, numDims, paddedNumTgt_)) {}
};

// ============================================================================
// Built-in kernels: EuclideanKernel, L1Kernel, SquaredEuclideanKernel
// ============================================================================
// Each kernel dispatches computeRowSlice to a 1-D, 2-D, or 3-D specialised
// SIMD path (2x-unrolled, single-pass) and falls back to a generic D-dim
// accumulation loop for higher dimensions. The 2-D specialisation matches the
// original kernel exactly (two simultaneous dimension loads per SIMD group).
//
/** L2 (Euclidean) distance: sqrt(sum_d (src_d - tgt_d)^2). */
class EuclideanKernel : public PointCloudKernel {
 public:
  using PointCloudKernel::PointCloudKernel;

  void computeRowSlice(uint64_t srcIdx, uint64_t colOffset, uint64_t numCols,
                       double* out) const override {
    simd::ComputeEuclidean(_pointCloudView(), srcIdx, colOffset, numCols, out);
  }

  double maxPossibleCost(size_t numSources, size_t numTargets) const override {
    auto spans = _bbSpans(numSources, numTargets);
    double sum = 0.0;
    for (double span : spans) sum += span * span;
    return std::sqrt(sum);
  }

  double computeArc(uint64_t src, uint64_t tgt) const override {
    double sum = 0.0;
    for (size_t d = 0; d < numDims_; ++d) {
      double dx = srcCoords_[d * paddedNumSrc_ + src] -
                  tgtCoords_[d * paddedNumTgt_ + tgt];
      sum += dx * dx;
    }
    return std::sqrt(sum);
  }
};

/** L1 (cityblock) distance: sum_d |src_d - tgt_d|. */
class L1Kernel : public PointCloudKernel {
 public:
  using PointCloudKernel::PointCloudKernel;

  void computeRowSlice(uint64_t srcIdx, uint64_t colOffset, uint64_t numCols,
                       double* out) const override {
    simd::ComputeL1(_pointCloudView(), srcIdx, colOffset, numCols, out);
  }

  double maxPossibleCost(size_t numSources, size_t numTargets) const override {
    auto spans = _bbSpans(numSources, numTargets);
    double sum = 0.0;
    for (double span : spans) sum += span;
    return sum;
  }

  double computeArc(uint64_t src, uint64_t tgt) const override {
    double sum = 0.0;
    for (size_t d = 0; d < numDims_; ++d)
      sum += std::abs(srcCoords_[d * paddedNumSrc_ + src] -
                      tgtCoords_[d * paddedNumTgt_ + tgt]);
    return sum;
  }
};

/** Squared L2 distance: sum_d (src_d - tgt_d)^2. */
class SquaredEuclideanKernel : public PointCloudKernel {
 public:
  using PointCloudKernel::PointCloudKernel;

  void computeRowSlice(uint64_t srcIdx, uint64_t colOffset, uint64_t numCols,
                       double* out) const override {
    simd::ComputeSquaredEuclidean(_pointCloudView(), srcIdx, colOffset, numCols, out);
  }

  double maxPossibleCost(size_t numSources, size_t numTargets) const override {
    auto spans = _bbSpans(numSources, numTargets);
    double sum = 0.0;
    for (double span : spans) sum += span * span;
    return sum;
  }

  double computeArc(uint64_t src, uint64_t tgt) const override {
    double sum = 0.0;
    for (size_t d = 0; d < numDims_; ++d) {
      double dx = srcCoords_[d * paddedNumSrc_ + src] -
                  tgtCoords_[d * paddedNumTgt_ + tgt];
      sum += dx * dx;
    }
    return sum;
  }
};

namespace detail {

inline std::shared_ptr<CostKernel> makePointCloudCostKernel(
    Metric metric, const double* srcCoords, size_t numSources,
    const double* tgtCoords, size_t numTargets, size_t numDims) {
  switch (metric) {
    case Metric::kL1:
      return std::make_shared<L1Kernel>(srcCoords, numSources, tgtCoords,
                                        numTargets, numDims);
    case Metric::kSquaredEuclidean:
      return std::make_shared<SquaredEuclideanKernel>(
          srcCoords, numSources, tgtCoords, numTargets, numDims);
    case Metric::kEuclidean:
    default:
      return std::make_shared<EuclideanKernel>(srcCoords, numSources, tgtCoords,
                                               numTargets, numDims);
  }
}

}  // namespace detail

// ============================================================================
// CallbackKernel — user-defined / FFI cost function (Numba-compatible)
// ============================================================================
/**
 * Cost kernel backed by user-supplied C function pointers.
 *
 * All function pointer signatures are C-compatible, making them suitable for
 * Numba @cfunc, ctypes, or any other language FFI.
 *
 * The ctx pointer is passed opaquely to every callback, allowing the user to
 * embed data pointers (e.g. a numpy array's data + shape metadata) without
 * any C++ coupling.
 *
 * Without an explicit bound or maxCostFn, maxPossibleCost performs a full
 * O(n*m) scan via batched row slices. Supply a bound for large problems.
 */
class CallbackKernel : public CostKernel {
 public:
  /** Populates out[0..numCols-1] = cost(src, tgt[colOffset..colOffset+numCols))
   */
  using SliceFn = fastest_ot_cost_slice_v1;

  /** Optional scalar optimization; null uses sliceFn with count=1. */
  using ArcFn = double (*)(uint64_t src, uint64_t tgt, void* ctx);

  /**
   * Returns an upper bound on max pairwise cost. Optional; nullptr triggers
   * O(n*m) fallback scan via row slices.
   */
  using MaxCostFn = double (*)(size_t numSources, size_t numTargets, void* ctx);

  CallbackKernel(SliceFn sliceFn, ArcFn arcFn, MaxCostFn maxCostFn, void* ctx)
      : sliceFn_(sliceFn), arcFn_(arcFn), maxCostFn_(maxCostFn), ctx_(ctx) {
    if (!sliceFn_) throw std::invalid_argument("sliceFn must not be null");
  }

  // FFI path: a supplied bound avoids scanning all costs.
  CallbackKernel(SliceFn sliceFn, void* ctx, std::optional<double> maxCost)
      : CallbackKernel(sliceFn, nullptr, nullptr, ctx) {
    if (maxCost && (!std::isfinite(*maxCost) || *maxCost < 0)) {
      throw std::invalid_argument("max_cost must be finite and nonnegative");
    }
    maxCost_ = maxCost;
  }

  void computeRowSlice(uint64_t srcIdx, uint64_t colOffset, uint64_t numCols,
                       double* out) const override {
    sliceFn_(srcIdx, colOffset, numCols, out, ctx_);
  }

  double maxPossibleCost(size_t numSources, size_t numTargets) const override {
    if (maxCost_) return *maxCost_;
    if (maxCostFn_) return maxCostFn_(numSources, numTargets, ctx_);
    // Scan for a missing bound: scan in batches rather than making n*m FFI calls.
    double maxCost = 0.0;
    constexpr size_t kBatchSize = 1024;
    std::vector<double> buffer(std::min(numTargets, kBatchSize));
    for (size_t i = 0; i < numSources; ++i) {
      for (size_t j = 0; j < numTargets; j += kBatchSize) {
        const size_t count = std::min(kBatchSize, numTargets - j);
        sliceFn_(i, j, count, buffer.data(), ctx_);
        for (size_t k = 0; k < count; ++k) {
          if (!std::isfinite(buffer[k]) || buffer[k] < 0) {
            throw std::invalid_argument("callback costs must be finite and nonnegative");
          }
          maxCost = std::max(maxCost, buffer[k]);
        }
      }
    }
    return maxCost;
  }

  double computeArc(uint64_t src, uint64_t tgt) const override {
    if (arcFn_) return arcFn_(src, tgt, ctx_);
    double result;
    sliceFn_(src, tgt, 1, &result, ctx_);
    return result;
  }

 private:
  SliceFn sliceFn_;
  ArcFn arcFn_;
  MaxCostFn maxCostFn_;
  void* ctx_;
  std::optional<double> maxCost_;
};

}  // namespace fastest_ot
