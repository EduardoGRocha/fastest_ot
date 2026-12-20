#include "reference_generator.h"

namespace {
void generate(const std::vector<std::pair<int, int>>& sizes) {
  // Both storage modes share the same reference. Process each case once.
  for (const auto& test : build_variants(sizes)) {
    if (!test.isLazy) continue;
    const auto instance = load_coord_instance(test.n, test.m, test.numDims);
    save_expected_result(test.n, test.m, test.numDims, test.metric, instance);
  }
}
}  // namespace

int main() {
  generate(kQuickTestSizes);
#ifdef FASTEST_OT_ENABLE_LARGE_TESTS
  generate(kLargeTestSizes);
#endif
}
