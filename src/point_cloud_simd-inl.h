// Target-specific definitions. Included by simd_kernels.cc for each target.
namespace hn = hwy::HWY_NAMESPACE;

class CloudRows {
 public:
  explicit CloudRows(const PointCloudView& view)
      : srcCoords_(view.sources),
        tgtCoords_(view.targets),
        paddedNumSrc_(view.sourceStride),
        paddedNumTgt_(view.targetStride),
        numDims_(view.dimensions) {}

 protected:
  const double* srcCoords_;
  const double* tgtCoords_;
  size_t paddedNumSrc_;
  size_t paddedNumTgt_;
  size_t numDims_;
};

class EuclideanRows : public CloudRows {
 public:
  using CloudRows::CloudRows;

  void computeRowSlice(uint64_t srcIdx, uint64_t colOffset, uint64_t numCols,
                       double* out) const {
    switch (numDims_) {
      case 1:
        return _rowSlice1D(srcIdx, colOffset, numCols, out);
      case 2:
        return _rowSlice2D(srcIdx, colOffset, numCols, out);
      case 3:
        return _rowSlice3D(srcIdx, colOffset, numCols, out);
      default:
        return _rowSliceND(srcIdx, colOffset, numCols, out);
    }
  }

 private:
  // 1-D: sqrt((sx - tx)^2) = |sx - tx|
  void _rowSlice1D(uint64_t srcIdx, uint64_t colOffset, uint64_t numCols,
                   double* out) const {
    using d_t = hn::ScalableTag<double>;
    const d_t d;
    const size_t N = hn::Lanes(d);
    const double sx = srcCoords_[srcIdx];
    const double* HWY_RESTRICT tX = tgtCoords_ + colOffset;
    const auto vSx = hn::Set(d, sx);
    uint64_t j = 0;
    for (; j + 2 * N <= numCols; j += 2 * N) {
      hn::StoreU(hn::Abs(hn::Sub(vSx, hn::LoadU(d, tX + j))), d, out + j);
      hn::StoreU(hn::Abs(hn::Sub(vSx, hn::LoadU(d, tX + j + N))), d,
                 out + j + N);
    }
    for (; j < numCols; ++j) out[j] = std::abs(sx - tX[j]);
  }

  // 2-D: sqrt(dx^2 + dy^2) — single-pass, two dimension loads per group.
  void _rowSlice2D(uint64_t srcIdx, uint64_t colOffset, uint64_t numCols,
                   double* out) const {
    using d_t = hn::ScalableTag<double>;
    const d_t d;
    const size_t N = hn::Lanes(d);
    const double sx = srcCoords_[srcIdx];
    const double sy = srcCoords_[paddedNumSrc_ + srcIdx];
    const double* HWY_RESTRICT tX = tgtCoords_ + colOffset;
    const double* HWY_RESTRICT tY = tgtCoords_ + paddedNumTgt_ + colOffset;
    const auto vSx = hn::Set(d, sx);
    const auto vSy = hn::Set(d, sy);
    uint64_t j = 0;
    for (; j + 2 * N <= numCols; j += 2 * N) {
      auto dx0 = hn::Sub(vSx, hn::LoadU(d, tX + j));
      auto dy0 = hn::Sub(vSy, hn::LoadU(d, tY + j));
      auto dx1 = hn::Sub(vSx, hn::LoadU(d, tX + j + N));
      auto dy1 = hn::Sub(vSy, hn::LoadU(d, tY + j + N));
      hn::StoreU(hn::Sqrt(hn::MulAdd(dx0, dx0, hn::Mul(dy0, dy0))), d, out + j);
      hn::StoreU(hn::Sqrt(hn::MulAdd(dx1, dx1, hn::Mul(dy1, dy1))), d,
                 out + j + N);
    }
    for (; j < numCols; ++j) {
      double dx = sx - tX[j];
      double dy = sy - tY[j];
      out[j] = std::sqrt(dx * dx + dy * dy);
    }
  }

  // 3-D: sqrt(dx^2 + dy^2 + dz^2) — single-pass, three dimension loads.
  void _rowSlice3D(uint64_t srcIdx, uint64_t colOffset, uint64_t numCols,
                   double* out) const {
    using d_t = hn::ScalableTag<double>;
    const d_t d;
    const size_t N = hn::Lanes(d);
    const double sx = srcCoords_[srcIdx];
    const double sy = srcCoords_[paddedNumSrc_ + srcIdx];
    const double sz = srcCoords_[2 * paddedNumSrc_ + srcIdx];
    const double* HWY_RESTRICT tX = tgtCoords_ + colOffset;
    const double* HWY_RESTRICT tY = tgtCoords_ + paddedNumTgt_ + colOffset;
    const double* HWY_RESTRICT tZ = tgtCoords_ + 2 * paddedNumTgt_ + colOffset;
    const auto vSx = hn::Set(d, sx);
    const auto vSy = hn::Set(d, sy);
    const auto vSz = hn::Set(d, sz);
    uint64_t j = 0;
    for (; j + 2 * N <= numCols; j += 2 * N) {
      auto dx0 = hn::Sub(vSx, hn::LoadU(d, tX + j));
      auto dy0 = hn::Sub(vSy, hn::LoadU(d, tY + j));
      auto dz0 = hn::Sub(vSz, hn::LoadU(d, tZ + j));
      auto dx1 = hn::Sub(vSx, hn::LoadU(d, tX + j + N));
      auto dy1 = hn::Sub(vSy, hn::LoadU(d, tY + j + N));
      auto dz1 = hn::Sub(vSz, hn::LoadU(d, tZ + j + N));
      hn::StoreU(hn::Sqrt(hn::MulAdd(dz0, dz0,
                                     hn::MulAdd(dx0, dx0, hn::Mul(dy0, dy0)))),
                 d, out + j);
      hn::StoreU(hn::Sqrt(hn::MulAdd(dz1, dz1,
                                     hn::MulAdd(dx1, dx1, hn::Mul(dy1, dy1)))),
                 d, out + j + N);
    }
    for (; j < numCols; ++j) {
      double dx = sx - tX[j];
      double dy = sy - tY[j];
      double dz = sz - tZ[j];
      out[j] = std::sqrt(dx * dx + dy * dy + dz * dz);
    }
  }

  // Keep a group of target sums in registers across all dimensions. This
  // avoids reloading/storing partial sums and a separate square-root pass.
  template <size_t kVectors>
  HWY_INLINE uint64_t _rowSliceNDBlocks(uint64_t srcIdx, uint64_t colOffset,
                                        uint64_t numCols, uint64_t begin,
                                        double* out) const {
    const hn::ScalableTag<double> d;
    const size_t lanes = hn::Lanes(d);
    const size_t block = kVectors * lanes;
    const uint64_t end = begin + (numCols - begin) / block * block;
    const double* target = tgtCoords_ + colOffset;
    const auto first = hn::Set(d, srcCoords_[srcIdx]);
    for (uint64_t j = begin; j < end; j += block) {
#if HWY_HAVE_SCALABLE
      auto dx = hn::Sub(first, hn::LoadU(d, target + j));
      auto sum = hn::Mul(dx, dx);
      for (size_t dim = 1; dim < numDims_; ++dim) {
        const auto source =
            hn::Set(d, srcCoords_[dim * paddedNumSrc_ + srcIdx]);
        dx = hn::Sub(source, hn::LoadU(d, target + dim * paddedNumTgt_ + j));
        sum = hn::MulAdd(dx, dx, sum);
      }
      hn::StoreU(hn::Sqrt(sum), d, out + j);
#else
      decltype(hn::Zero(d)) sums[kVectors];
      for (size_t vectorIdx = 0; vectorIdx < kVectors; ++vectorIdx) {
        auto dx = hn::Sub(first, hn::LoadU(d, target + j + vectorIdx * lanes));
        sums[vectorIdx] = hn::Mul(dx, dx);
      }
      for (size_t dim = 1; dim < numDims_; ++dim) {
        const auto source =
            hn::Set(d, srcCoords_[dim * paddedNumSrc_ + srcIdx]);
        const double* values = target + dim * paddedNumTgt_ + j;
        for (size_t vectorIdx = 0; vectorIdx < kVectors; ++vectorIdx) {
          auto dx = hn::Sub(source, hn::LoadU(d, values + vectorIdx * lanes));
          sums[vectorIdx] = hn::MulAdd(dx, dx, sums[vectorIdx]);
        }
      }
      for (size_t vectorIdx = 0; vectorIdx < kVectors; ++vectorIdx) {
        hn::StoreU(hn::Sqrt(sums[vectorIdx]), d, out + j + vectorIdx * lanes);
      }
#endif
    }
    return end;
  }

  void _rowSliceND(uint64_t srcIdx, uint64_t colOffset, uint64_t numCols,
                   double* out) const {
    if (numDims_ == 0) {
      std::fill(out, out + numCols, 0.0);
      return;
    }
#if HWY_HAVE_SCALABLE
    auto j = _rowSliceNDBlocks<1>(srcIdx, colOffset, numCols, 0, out);
#else
    uint64_t j = _rowSliceNDBlocks<8>(srcIdx, colOffset, numCols, 0, out);
    if (j == numCols) return;
    j = _rowSliceNDBlocks<2>(srcIdx, colOffset, numCols, j, out);
    j = _rowSliceNDBlocks<1>(srcIdx, colOffset, numCols, j, out);
#endif
    // Only the final incomplete vector uses scalar arithmetic.
    const double* target = tgtCoords_ + colOffset;
    for (; j < numCols; ++j) {
      double dx = srcCoords_[srcIdx] - target[j];
      double sum = dx * dx;
      for (size_t dim = 1; dim < numDims_; ++dim) {
        dx = srcCoords_[dim * paddedNumSrc_ + srcIdx] -
             target[dim * paddedNumTgt_ + j];
        sum = std::fma(dx, dx, sum);
      }
      out[j] = std::sqrt(sum);
    }
  }
};

void ComputeEuclidean(const PointCloudView& view, uint64_t source,
                      uint64_t begin, uint64_t count, double* out) {
  EuclideanRows(view).computeRowSlice(source, begin, count, out);
}

class L1Rows : public CloudRows {
 public:
  using CloudRows::CloudRows;

  void computeRowSlice(uint64_t srcIdx, uint64_t colOffset, uint64_t numCols,
                       double* out) const {
    switch (numDims_) {
      case 1:
        return _rowSlice1D(srcIdx, colOffset, numCols, out);
      case 2:
        return _rowSlice2D(srcIdx, colOffset, numCols, out);
      case 3:
        return _rowSlice3D(srcIdx, colOffset, numCols, out);
      default:
        return _rowSliceND(srcIdx, colOffset, numCols, out);
    }
  }

 private:
  // 1-D: |sx - tx|
  void _rowSlice1D(uint64_t srcIdx, uint64_t colOffset, uint64_t numCols,
                   double* out) const {
    using d_t = hn::ScalableTag<double>;
    const d_t d;
    const size_t N = hn::Lanes(d);
    const double sx = srcCoords_[srcIdx];
    const double* HWY_RESTRICT tX = tgtCoords_ + colOffset;
    const auto vSx = hn::Set(d, sx);
    uint64_t j = 0;
    for (; j + 2 * N <= numCols; j += 2 * N) {
      hn::StoreU(hn::Abs(hn::Sub(vSx, hn::LoadU(d, tX + j))), d, out + j);
      hn::StoreU(hn::Abs(hn::Sub(vSx, hn::LoadU(d, tX + j + N))), d,
                 out + j + N);
    }
    for (; j < numCols; ++j) out[j] = std::abs(sx - tX[j]);
  }

  // 2-D: |dx| + |dy| — single-pass.
  void _rowSlice2D(uint64_t srcIdx, uint64_t colOffset, uint64_t numCols,
                   double* out) const {
    using d_t = hn::ScalableTag<double>;
    const d_t d;
    const size_t N = hn::Lanes(d);
    const double sx = srcCoords_[srcIdx];
    const double sy = srcCoords_[paddedNumSrc_ + srcIdx];
    const double* HWY_RESTRICT tX = tgtCoords_ + colOffset;
    const double* HWY_RESTRICT tY = tgtCoords_ + paddedNumTgt_ + colOffset;
    const auto vSx = hn::Set(d, sx);
    const auto vSy = hn::Set(d, sy);
    uint64_t j = 0;
    for (; j + 2 * N <= numCols; j += 2 * N) {
      auto r0 = hn::Add(hn::Abs(hn::Sub(vSx, hn::LoadU(d, tX + j))),
                        hn::Abs(hn::Sub(vSy, hn::LoadU(d, tY + j))));
      auto r1 = hn::Add(hn::Abs(hn::Sub(vSx, hn::LoadU(d, tX + j + N))),
                        hn::Abs(hn::Sub(vSy, hn::LoadU(d, tY + j + N))));
      hn::StoreU(r0, d, out + j);
      hn::StoreU(r1, d, out + j + N);
    }
    for (; j < numCols; ++j)
      out[j] = std::abs(sx - tX[j]) + std::abs(sy - tY[j]);
  }

  // 3-D: |dx| + |dy| + |dz| — single-pass.
  void _rowSlice3D(uint64_t srcIdx, uint64_t colOffset, uint64_t numCols,
                   double* out) const {
    using d_t = hn::ScalableTag<double>;
    const d_t d;
    const size_t N = hn::Lanes(d);
    const double sx = srcCoords_[srcIdx];
    const double sy = srcCoords_[paddedNumSrc_ + srcIdx];
    const double sz = srcCoords_[2 * paddedNumSrc_ + srcIdx];
    const double* HWY_RESTRICT tX = tgtCoords_ + colOffset;
    const double* HWY_RESTRICT tY = tgtCoords_ + paddedNumTgt_ + colOffset;
    const double* HWY_RESTRICT tZ = tgtCoords_ + 2 * paddedNumTgt_ + colOffset;
    const auto vSx = hn::Set(d, sx);
    const auto vSy = hn::Set(d, sy);
    const auto vSz = hn::Set(d, sz);
    uint64_t j = 0;
    for (; j + 2 * N <= numCols; j += 2 * N) {
      auto r0 = hn::Add(hn::Add(hn::Abs(hn::Sub(vSx, hn::LoadU(d, tX + j))),
                                hn::Abs(hn::Sub(vSy, hn::LoadU(d, tY + j)))),
                        hn::Abs(hn::Sub(vSz, hn::LoadU(d, tZ + j))));
      auto r1 =
          hn::Add(hn::Add(hn::Abs(hn::Sub(vSx, hn::LoadU(d, tX + j + N))),
                          hn::Abs(hn::Sub(vSy, hn::LoadU(d, tY + j + N)))),
                  hn::Abs(hn::Sub(vSz, hn::LoadU(d, tZ + j + N))));
      hn::StoreU(r0, d, out + j);
      hn::StoreU(r1, d, out + j + N);
    }
    for (; j < numCols; ++j)
      out[j] =
          std::abs(sx - tX[j]) + std::abs(sy - tY[j]) + std::abs(sz - tZ[j]);
  }

  // N-D: accumulate |diff| over all dims.
  void _rowSliceND(uint64_t srcIdx, uint64_t colOffset, uint64_t numCols,
                   double* out) const {
    using d_t = hn::ScalableTag<double>;
    const d_t d;
    const size_t N = hn::Lanes(d);
    const double* srcPtr = srcCoords_;
    const double* tgtPtr = tgtCoords_;
    std::fill(out, out + numCols, 0.0);
    for (size_t dim = 0; dim < numDims_; ++dim) {
      const double sx = srcPtr[dim * paddedNumSrc_ + srcIdx];
      const double* HWY_RESTRICT tgtDim =
          tgtPtr + dim * paddedNumTgt_ + colOffset;
      const auto vSx = hn::Set(d, sx);
      uint64_t j = 0;
      for (; j + 2 * N <= numCols; j += 2 * N) {
        hn::StoreU(hn::Add(hn::LoadU(d, out + j),
                           hn::Abs(hn::Sub(vSx, hn::LoadU(d, tgtDim + j)))),
                   d, out + j);
        hn::StoreU(hn::Add(hn::LoadU(d, out + j + N),
                           hn::Abs(hn::Sub(vSx, hn::LoadU(d, tgtDim + j + N)))),
                   d, out + j + N);
      }
      for (; j < numCols; ++j) out[j] += std::abs(sx - tgtDim[j]);
    }
  }
};

void ComputeL1(const PointCloudView& view, uint64_t source, uint64_t begin,
               uint64_t count, double* out) {
  L1Rows(view).computeRowSlice(source, begin, count, out);
}

class SquaredEuclideanRows : public CloudRows {
 public:
  using CloudRows::CloudRows;

  void computeRowSlice(uint64_t srcIdx, uint64_t colOffset, uint64_t numCols,
                       double* out) const {
    switch (numDims_) {
      case 1:
        return _rowSlice1D(srcIdx, colOffset, numCols, out);
      case 2:
        return _rowSlice2D(srcIdx, colOffset, numCols, out);
      case 3:
        return _rowSlice3D(srcIdx, colOffset, numCols, out);
      default:
        return _rowSliceND(srcIdx, colOffset, numCols, out);
    }
  }

 private:
  // 1-D: (sx - tx)^2
  void _rowSlice1D(uint64_t srcIdx, uint64_t colOffset, uint64_t numCols,
                   double* out) const {
    using d_t = hn::ScalableTag<double>;
    const d_t d;
    const size_t N = hn::Lanes(d);
    const double sx = srcCoords_[srcIdx];
    const double* HWY_RESTRICT tX = tgtCoords_ + colOffset;
    const auto vSx = hn::Set(d, sx);
    uint64_t j = 0;
    for (; j + 2 * N <= numCols; j += 2 * N) {
      auto dx0 = hn::Sub(vSx, hn::LoadU(d, tX + j));
      auto dx1 = hn::Sub(vSx, hn::LoadU(d, tX + j + N));
      hn::StoreU(hn::Mul(dx0, dx0), d, out + j);
      hn::StoreU(hn::Mul(dx1, dx1), d, out + j + N);
    }
    for (; j < numCols; ++j) {
      double dx = sx - tX[j];
      out[j] = dx * dx;
    }
  }

  // 2-D: dx^2 + dy^2 — single-pass.
  void _rowSlice2D(uint64_t srcIdx, uint64_t colOffset, uint64_t numCols,
                   double* out) const {
    using d_t = hn::ScalableTag<double>;
    const d_t d;
    const size_t N = hn::Lanes(d);
    const double sx = srcCoords_[srcIdx];
    const double sy = srcCoords_[paddedNumSrc_ + srcIdx];
    const double* HWY_RESTRICT tX = tgtCoords_ + colOffset;
    const double* HWY_RESTRICT tY = tgtCoords_ + paddedNumTgt_ + colOffset;
    const auto vSx = hn::Set(d, sx);
    const auto vSy = hn::Set(d, sy);
    uint64_t j = 0;
    for (; j + 2 * N <= numCols; j += 2 * N) {
      auto dx0 = hn::Sub(vSx, hn::LoadU(d, tX + j));
      auto dy0 = hn::Sub(vSy, hn::LoadU(d, tY + j));
      auto dx1 = hn::Sub(vSx, hn::LoadU(d, tX + j + N));
      auto dy1 = hn::Sub(vSy, hn::LoadU(d, tY + j + N));
      hn::StoreU(hn::MulAdd(dx0, dx0, hn::Mul(dy0, dy0)), d, out + j);
      hn::StoreU(hn::MulAdd(dx1, dx1, hn::Mul(dy1, dy1)), d, out + j + N);
    }
    for (; j < numCols; ++j) {
      double dx = sx - tX[j];
      double dy = sy - tY[j];
      out[j] = dx * dx + dy * dy;
    }
  }

  // 3-D: dx^2 + dy^2 + dz^2 — single-pass.
  void _rowSlice3D(uint64_t srcIdx, uint64_t colOffset, uint64_t numCols,
                   double* out) const {
    using d_t = hn::ScalableTag<double>;
    const d_t d;
    const size_t N = hn::Lanes(d);
    const double sx = srcCoords_[srcIdx];
    const double sy = srcCoords_[paddedNumSrc_ + srcIdx];
    const double sz = srcCoords_[2 * paddedNumSrc_ + srcIdx];
    const double* HWY_RESTRICT tX = tgtCoords_ + colOffset;
    const double* HWY_RESTRICT tY = tgtCoords_ + paddedNumTgt_ + colOffset;
    const double* HWY_RESTRICT tZ = tgtCoords_ + 2 * paddedNumTgt_ + colOffset;
    const auto vSx = hn::Set(d, sx);
    const auto vSy = hn::Set(d, sy);
    const auto vSz = hn::Set(d, sz);
    uint64_t j = 0;
    for (; j + 2 * N <= numCols; j += 2 * N) {
      auto dx0 = hn::Sub(vSx, hn::LoadU(d, tX + j));
      auto dy0 = hn::Sub(vSy, hn::LoadU(d, tY + j));
      auto dz0 = hn::Sub(vSz, hn::LoadU(d, tZ + j));
      auto dx1 = hn::Sub(vSx, hn::LoadU(d, tX + j + N));
      auto dy1 = hn::Sub(vSy, hn::LoadU(d, tY + j + N));
      auto dz1 = hn::Sub(vSz, hn::LoadU(d, tZ + j + N));
      hn::StoreU(hn::MulAdd(dz0, dz0, hn::MulAdd(dx0, dx0, hn::Mul(dy0, dy0))),
                 d, out + j);
      hn::StoreU(hn::MulAdd(dz1, dz1, hn::MulAdd(dx1, dx1, hn::Mul(dy1, dy1))),
                 d, out + j + N);
    }
    for (; j < numCols; ++j) {
      double dx = sx - tX[j];
      double dy = sy - tY[j];
      double dz = sz - tZ[j];
      out[j] = dx * dx + dy * dy + dz * dz;
    }
  }

  // N-D: accumulate squared diffs over all dims (no final sqrt).
  void _rowSliceND(uint64_t srcIdx, uint64_t colOffset, uint64_t numCols,
                   double* out) const {
    using d_t = hn::ScalableTag<double>;
    const d_t d;
    const size_t N = hn::Lanes(d);
    const double* srcPtr = srcCoords_;
    const double* tgtPtr = tgtCoords_;
    std::fill(out, out + numCols, 0.0);
    for (size_t dim = 0; dim < numDims_; ++dim) {
      const double sx = srcPtr[dim * paddedNumSrc_ + srcIdx];
      const double* HWY_RESTRICT tgtDim =
          tgtPtr + dim * paddedNumTgt_ + colOffset;
      const auto vSx = hn::Set(d, sx);
      uint64_t j = 0;
      for (; j + 2 * N <= numCols; j += 2 * N) {
        auto dx0 = hn::Sub(vSx, hn::LoadU(d, tgtDim + j));
        auto dx1 = hn::Sub(vSx, hn::LoadU(d, tgtDim + j + N));
        hn::StoreU(hn::MulAdd(dx0, dx0, hn::LoadU(d, out + j)), d, out + j);
        hn::StoreU(hn::MulAdd(dx1, dx1, hn::LoadU(d, out + j + N)), d,
                   out + j + N);
      }
      for (; j < numCols; ++j) {
        double dx = sx - tgtDim[j];
        out[j] += dx * dx;
      }
    }
  }
};

void ComputeSquaredEuclidean(const PointCloudView& view, uint64_t source,
                             uint64_t begin, uint64_t count, double* out) {
  SquaredEuclideanRows(view).computeRowSlice(source, begin, count, out);
}
