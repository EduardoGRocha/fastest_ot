#include <gtest/gtest.h>

#include <cstdint>

#include "fastest_ot/basis_tree.h"

namespace fastest_ot {
namespace {

void CheckBasisTree(const BasisTree<uint32_t, uint64_t>& tree) {
  constexpr uint32_t count = 5;
  auto isDescendant = [&](uint32_t node, uint32_t ancestor) {
    for (uint32_t steps = 0; steps < count; ++steps) {
      if (node == ancestor) return true;
      if (node == tree.root()) return false;
      node = tree.parent(node);
    }
    ADD_FAILURE() << "parent cycle";
    return false;
  };
  for (uint32_t node = 0; node < count; ++node) {
    EXPECT_EQ(tree.dfsPrev(tree.dfsNext(node)), node);
    uint32_t descendants = 0;
    for (uint32_t candidateNode = 0; candidateNode < count; ++candidateNode)
      descendants += isDescendant(candidateNode, node);
    ASSERT_EQ(tree.subtreeSize(node), descendants);
    auto cursor = node;
    uint32_t last = node;
    for (uint32_t i = 0; i < descendants; ++i) {
      EXPECT_TRUE(isDescendant(cursor, node));
      last = cursor;
      cursor = tree.dfsNext(cursor);
    }
    EXPECT_EQ(tree.subtreeLast(node), last);
    if (node != tree.root() && tree.parent(node) != tree.root()) {
      const auto arc = tree.parentArc(node);
      const auto source = arc / 2;
      const auto target = arc % 2 + 2;
      EXPECT_TRUE((source == node && target == tree.parent(node)) ||
                  (source == tree.parent(node) && target == node));
      EXPECT_EQ(tree.parentArcPointsUp(node), source == node);
    }
  }
}

TEST(BasisTreeTest, ExchangesPreserveThreadSubtreeAndParentArcInvariants) {
  // Given a star basis with two sources and two targets
  BasisTree<uint32_t, uint64_t> tree;
  tree.initializeStar(2, 2, [](uint32_t node) { return node < 2; });
  CheckBasisTree(tree);

  // When the first artificial edge is exchanged
  tree.exchangeEdge({2, 0, 4, 2}, 0);

  // Then the basis invariants hold
  CheckBasisTree(tree);

  // When a second artificial edge is exchanged
  tree.exchangeEdge({3, 1, 4, 3}, 1);

  // Then the invariants still hold
  CheckBasisTree(tree);

  // When the final exchange joins the two branches
  tree.exchangeEdge({3, 0, 4, 1}, 0);

  // Then the invariants hold and the branches have the expected ancestry
  CheckBasisTree(tree);
  EXPECT_EQ(tree.parent(1), 3);
  EXPECT_EQ(tree.parent(3), 0);
  EXPECT_EQ(tree.commonAncestor(1, 2), 0);
}

}  // namespace
}  // namespace fastest_ot
