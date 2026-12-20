#pragma once

#include <cstddef>
#include <cstdint>

namespace fastest_ot::simd {

struct PointCloudView {
  const double* sources;
  const double* targets;
  std::size_t sourceStride;
  std::size_t targetStride;
  std::size_t dimensions;
};

std::size_t DoubleLanes();
void ComputeEuclidean(const PointCloudView& view, std::uint64_t source,
                      std::uint64_t begin, std::uint64_t count, double* out);
void ComputeL1(const PointCloudView& view, std::uint64_t source,
               std::uint64_t begin, std::uint64_t count, double* out);
void ComputeSquaredEuclidean(const PointCloudView& view, std::uint64_t source,
                             std::uint64_t begin, std::uint64_t count,
                             double* out);

struct ReducedCostMinimum {
  double cost;
  std::int64_t offset;  // -1 when no negative reduced cost was found.
};

ReducedCostMinimum ScanReducedCosts(const double* costs, const double* targets,
                                    double sourcePotential,
                                    const std::int8_t* eligible,
                                    std::size_t count);

}  // namespace fastest_ot::simd
