#include <gtest/gtest.h>

#include <cstdint>

#include "fastest_ot/tree_arc_index.h"

namespace fastest_ot {
namespace {

TEST(TreeArcIndexTest, MembershipSurvivesInlineSpillAndArtificialExchanges) {
  // Given enough tree arcs at one source to spill out of inline storage
  TreeArcIndex<uint64_t> index(2, 80, 40, 3);
  for (uint64_t arc = 0; arc < 16; ++arc) index.insertTreeArc(arc);

  // When every other arc is removed
  for (uint64_t arc = 0; arc < 16; arc += 2) index.eraseTreeArc(arc);

  // Then only the odd arcs remain at the first source
  for (uint64_t arc = 0; arc < 16; ++arc)
    EXPECT_EQ(index.isTree(arc), arc % 2 == 1);
  EXPECT_EQ(index.treeArcsForSource(0).size(), 8);

  // When an arc is inserted at the second source
  index.insertTreeArc(41);

  // Then that source reports its single arc
  EXPECT_EQ(index.treeArcsForSource(1).size(), 1);

  // When two artificial arcs are inserted and the first is removed
  index.insertTreeArc(80);
  index.insertTreeArc(82);
  index.eraseTreeArc(80);

  // Then only the second artificial arc remains
  EXPECT_FALSE(index.isTree(80));
  EXPECT_TRUE(index.isTree(82));
}

}  // namespace
}  // namespace fastest_ot
