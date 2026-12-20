#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Native cost ABI v1. Fill out[k] = cost(source, target_begin + k).
 * A call never crosses a source row; count can be one or a full row.
 * May run concurrently on native threads without the Python GIL.
 * Context/data must stay valid and immutable throughout the solver lifetime.
 * Write only out[0..count); do not retain out or throw across this boundary.
 */
typedef void (*fastest_ot_cost_slice_v1)(uint64_t source, uint64_t target_begin,
                                         uint64_t count, double* out,
                                         void* user_data);

#ifdef __cplusplus
}
#endif
