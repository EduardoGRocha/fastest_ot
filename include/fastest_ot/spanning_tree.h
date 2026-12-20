#pragma once

#include "basis_tree.h"

// Compatibility name for clients including the former tree header.
template <typename NodeType, typename ArcType>
using SpanningTree = fastest_ot::BasisTree<NodeType, ArcType>;
