# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False
from libc.stdint cimport uint64_t
from libc.math cimport sqrt, fabs, fma

# A restrict-qualified local output pointer gives GCC the same no-alias promise
# as the C callback. The callback contract guarantees it is disjoint from data.
cdef extern from *:
    """
    #include "fastest_ot/compiler.h"
    typedef double* FASTEST_OT_RESTRICT euclidean_output;
    """
    ctypedef double* euclidean_output

cdef api void euclidean_slice(uint64_t row, uint64_t begin, uint64_t count,
                             double* output, void* context) noexcept nogil:
    cdef const uint64_t* meta = <const uint64_t*>context
    cdef uint64_t source_stride = meta[0]
    cdef uint64_t target_stride = meta[1]
    cdef uint64_t dims = meta[2]
    cdef const double* src = <const double*>(meta + 8)
    cdef const double* tgt = src + dims * source_stride + begin
    cdef const double* ty
    cdef const double* tz
    cdef const double* td
    cdef euclidean_output out = output
    cdef uint64_t k, d
    cdef double sx = src[row]
    cdef double sy, sz, dx, dy, dz, value
    cdef double total = 0.0
    # Single-arc fast path uses dimension-order accumulation.
    if count == 1:
        for d in range(dims):
            dx = src[d * source_stride + row] - tgt[d * target_stride]
            total = fma(dx, dx, total)
        out[0] = sqrt(total)
        return
    # Specialize common low-dimensional batches for straight-line SIMD loops.
    if dims == 1:
        for k in range(count):
            out[k] = fabs(sx - tgt[k])
    elif dims == 2:
        sy = src[source_stride + row]
        ty = tgt + target_stride
        for k in range(count):
            dx = sx - tgt[k]
            dy = sy - ty[k]
            out[k] = sqrt(fma(dx, dx, dy * dy))
    elif dims == 3:
        sy = src[source_stride + row]
        sz = src[2 * source_stride + row]
        ty = tgt + target_stride
        tz = tgt + 2 * target_stride
        for k in range(count):
            dx = sx - tgt[k]
            dy = sy - ty[k]
            dz = sz - tz[k]
            out[k] = sqrt(fma(dz, dz, fma(dx, dx, dy * dy)))
    else:
        for k in range(count):
            dx = sx - tgt[k]
            out[k] = dx * dx
        for d in range(1, dims):
            value = src[d * source_stride + row]
            td = tgt + d * target_stride
            for k in range(count):
                dx = value - td[k]
                out[k] = fma(dx, dx, out[k])
        for k in range(count):
            out[k] = sqrt(out[k])
