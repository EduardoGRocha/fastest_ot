#include "fastest_ot/tree_arc_index.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "fastest_ot/sparse_costs.h"

namespace fastest_ot {
namespace {

TEST(TreeArcIndexTest, SparseMembershipUsesRowLocalPositionsAfterSpilling) {
  // Given a second row with gaps between the stored columns
  const std::vector<int64_t> offsets{0, 1, 8};
  const std::vector<int64_t> columns{0, 1, 3, 5, 7, 9, 11, 13};
  const std::vector<double> values(8, 1);
  SparseCostKernel costs(2, 15, offsets, columns, values);
  TreeArcIndex<uint64_t> index(2, 30, 15, 17, &costs);
  for (uint32_t pos = 0; pos < 7; ++pos) {
    index.insertTreeArc(15 + columns[pos + 1], pos);
  }

  // When the second stored route leaves the tree
  index.eraseTreeArc(18);

  // Then membership uses solver IDs and pricing sees compact positions.
  EXPECT_FALSE(index.isTree(18));
  EXPECT_FALSE(index.isTree(17));
  EXPECT_TRUE(index.isTree(28));
  const auto positions = index.treePositionsForSource(1);
  ASSERT_EQ(positions.size(), 6);
  EXPECT_EQ(std::count(positions.begin(), positions.end(), 1), 0);
  EXPECT_EQ(std::count(positions.begin(), positions.end(), 6), 1);
}

TEST(TreeArcIndexTest, MembershipSurvivesInlineSpillAndArtificialExchanges) {
  // Given enough tree arcs at one source to spill out of inline storage
  TreeArcIndex<uint64_t> index(2, 80, 40, 3);
  for (uint64_t arc = 0; arc < 16; ++arc) index.insertTreeArc(arc);

  // When every other arc is removed
  for (uint64_t arc = 0; arc < 16; arc += 2) index.eraseTreeArc(arc);

  // Then only the odd arcs remain at the first source
  for (uint64_t arc = 0; arc < 16; ++arc)
    EXPECT_EQ(index.isTree(arc), arc % 2 == 1);
  EXPECT_EQ(index.treePositionsForSource(0).size(), 8);

  // When an arc is inserted at the second source
  index.insertTreeArc(41);

  // Then that source reports its single arc
  EXPECT_EQ(index.treePositionsForSource(1).size(), 1);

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
