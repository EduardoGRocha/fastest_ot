#include "levenshtein_impl.h"

// Export a plain C symbol from the shared library.
void levenshtein_slice(uint64_t source, uint64_t target_begin, uint64_t count,
                       double* out, void* context) {
  edit_cost_slice(source, target_begin, count, out, context);
}
