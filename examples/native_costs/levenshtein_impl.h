#pragma once

#include "fastest_ot/cost_callback.h"

// Private scratch per invocation; the Python encoder rejects lengths > 256.
// No Python calls, shared mutation, or allocation inside the callback.
static inline void edit_cost_slice(uint64_t source, uint64_t target_begin,
                                   uint64_t count, double* out, void* context) {
  const uint32_t* data = (const uint32_t*)context;
  const uint32_t* offsets = data + 5;
  const uint8_t* bytes = (const uint8_t*)(offsets + data[1] + 1);
  const uint8_t* src_bytes = bytes + offsets[source];
  const uint32_t src_len = offsets[source + 1] - offsets[source];
  uint32_t distances[257];
  for (uint64_t k = 0; k < count; ++k) {
    const uint64_t target = data[0] + target_begin + k;
    const uint8_t* tgt_bytes = bytes + offsets[target];
    const uint32_t tgt_len = offsets[target + 1] - offsets[target];
    for (uint32_t j = 0; j <= tgt_len; ++j) distances[j] = j;
    for (uint32_t i = 1; i <= src_len; ++i) {
      uint32_t diagonal = distances[0];
      distances[0] = i;
      for (uint32_t j = 1; j <= tgt_len; ++j) {
        const uint32_t above = distances[j];
        uint32_t best = above + 1;
        if (distances[j - 1] + 1 < best) best = distances[j - 1] + 1;
        const uint32_t substitution =
            diagonal + (src_bytes[i - 1] != tgt_bytes[j - 1]);
        if (substitution < best) best = substitution;
        distances[j] = best;
        diagonal = above;
      }
    }
    const uint32_t length = src_len > tgt_len ? src_len : tgt_len;
    out[k] = data[2] && length ? (double)distances[tgt_len] / length
                               : (double)distances[tgt_len];
  }
}
