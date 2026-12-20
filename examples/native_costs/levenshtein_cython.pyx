# cython: language_level=3
from libc.stdint cimport uint64_t

# The distance loop is shared with the C example; this entry point is exported
# through Cython's __pyx_capi__, without requiring Numba to extract its address.
cdef extern from "levenshtein_impl.h":
    void edit_cost_slice(uint64_t, uint64_t, uint64_t, double*, void*) noexcept nogil

cdef api void levenshtein_slice(uint64_t source, uint64_t target_begin,
                               uint64_t count, double* out,
                               void* context) noexcept nogil:
    edit_cost_slice(source, target_begin, count, out, context)
