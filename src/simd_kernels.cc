#include "fastest_ot/simd_kernels.h"

#include <algorithm>
#include <cmath>

#if !defined(FASTEST_OT_STATIC_SIMD)
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "simd_kernels.cc"
#include "hwy/foreach_target.h"
#endif
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace fastest_ot::simd {
namespace HWY_NAMESPACE {

#include "point_cloud_simd-inl.h"
#include "reduced_cost_simd-inl.h"

size_t DoubleLanes() { return hn::Lanes(hn::ScalableTag<double>{}); }

}  // namespace HWY_NAMESPACE
}  // namespace fastest_ot::simd
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace fastest_ot::simd {
#if defined(FASTEST_OT_STATIC_SIMD)
#define FASTEST_OT_SIMD_CALL(name) HWY_STATIC_DISPATCH(name)
#else
#define FASTEST_OT_SIMD_CALL(name) HWY_DYNAMIC_DISPATCH(name)
HWY_EXPORT(DoubleLanes);
HWY_EXPORT(ComputeEuclidean);
HWY_EXPORT(ComputeL1);
HWY_EXPORT(ComputeSquaredEuclidean);
HWY_EXPORT(ScanReducedCosts);
#endif

size_t DoubleLanes() { return FASTEST_OT_SIMD_CALL(DoubleLanes)(); }

void ComputeEuclidean(const PointCloudView& view, uint64_t source,
                      uint64_t begin, uint64_t count, double* out) {
  FASTEST_OT_SIMD_CALL(ComputeEuclidean)(view, source, begin, count, out);
}

void ComputeL1(const PointCloudView& view, uint64_t source, uint64_t begin,
               uint64_t count, double* out) {
  FASTEST_OT_SIMD_CALL(ComputeL1)(view, source, begin, count, out);
}

void ComputeSquaredEuclidean(const PointCloudView& view, uint64_t source,
                             uint64_t begin, uint64_t count, double* out) {
  FASTEST_OT_SIMD_CALL(ComputeSquaredEuclidean)
  (view, source, begin, count, out);
}

ReducedCostMinimum ScanReducedCosts(const double* costs, const double* targets,
                                    double sourcePotential,
                                    const int8_t* eligible, size_t count) {
  return FASTEST_OT_SIMD_CALL(ScanReducedCosts)(costs, targets, sourcePotential,
                                                eligible, count);
}

#undef FASTEST_OT_SIMD_CALL
}  // namespace fastest_ot::simd
#endif
