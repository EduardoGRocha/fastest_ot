#include "fastest_ot/compiler.h"

#include <math.h>
#include <stdint.h>

#include "fastest_ot/cost_callback.h"

// Context: eight uint64 words, then padded SoA source and target doubles.
// Header: source stride, target stride, dimensions, n, m, total double words.
// Output never aliases the context. No allocation or nested parallelism.
#ifdef __cplusplus
extern "C"
#endif
void euclidean_slice(uint64_t row, uint64_t begin, uint64_t count,
                     double* FASTEST_OT_RESTRICT out, void* context) {
  const uint64_t* meta = (const uint64_t*)context;
  const uint64_t source_stride = meta[0];
  const uint64_t target_stride = meta[1];
  const uint64_t dims = meta[2];
  const double* src = (const double*)(meta + 8);
  const double* tgt = src + dims * source_stride + begin;
  // Single-arc fast path uses dimension-order accumulation.
  if (count == 1) {
    double sum = 0.0;
    for (uint64_t d = 0; d < dims; ++d) {
      const double delta =
          src[d * source_stride + row] - tgt[d * target_stride];
      sum = fma(delta, delta, sum);
    }
    out[0] = sqrt(sum);
    return;
  }
  const double sx = src[row];
  // Specialize common low-dimensional batches for straight-line SIMD loops.
  if (dims == 1) {
    for (uint64_t k = 0; k < count; ++k) out[k] = fabs(sx - tgt[k]);
  } else if (dims == 2) {
    const double sy = src[source_stride + row];
    const double* ty = tgt + target_stride;
    for (uint64_t k = 0; k < count; ++k) {
      const double dx = sx - tgt[k];
      const double dy = sy - ty[k];
      out[k] = sqrt(fma(dx, dx, dy * dy));
    }
  } else if (dims == 3) {
    const double sy = src[source_stride + row];
    const double sz = src[2 * source_stride + row];
    const double* ty = tgt + target_stride;
    const double* tz = tgt + 2 * target_stride;
    for (uint64_t k = 0; k < count; ++k) {
      const double dx = sx - tgt[k];
      const double dy = sy - ty[k];
      const double dz = sz - tz[k];
      out[k] = sqrt(fma(dz, dz, fma(dx, dx, dy * dy)));
    }
  } else {
    // Dimension-major vector loops, keeping one source coordinate in a register.
    // Initialize from dimension zero instead of a separate zero-fill pass.
    for (uint64_t k = 0; k < count; ++k) {
      const double dx = sx - tgt[k];
      out[k] = dx * dx;
    }
    for (uint64_t d = 1; d < dims; ++d) {
      const double value = src[d * source_stride + row];
      const double* td = tgt + d * target_stride;
      for (uint64_t k = 0; k < count; ++k) {
        const double dx = value - td[k];
        out[k] = fma(dx, dx, out[k]);
      }
    }
    for (uint64_t k = 0; k < count; ++k) out[k] = sqrt(out[k]);
  }
}
