#pragma once

#include "entering_arc_search.h"

namespace fastest_ot {
// Compatibility name; endpoint records are now private to the search.
template <typename NodesType, typename ArcsType, typename SourceTarget,
          typename Cost>
using ParallelPivotSearch = ParallelEnteringArcSearch<NodesType, ArcsType, Cost>;
}  // namespace fastest_ot
