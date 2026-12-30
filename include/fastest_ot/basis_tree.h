#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <vector>

namespace fastest_ot {

template <typename NodeType, typename ArcType>
class BasisTree {
  using NodeVector = std::vector<NodeType>;
  using ArcVector = std::vector<ArcType>;
  using BoolVector = std::vector<char>;

 public:
  // Fused node data: subtreeLast, dfsPrev packed together for improved L1
  // cache locality in hot pivot() loop. `parentArc` used to be stored here too,
  // but since the graph is a dense (complete) bipartite graph, the arc
  // connecting a node to its parent is fully determined by their node ids
  // (and doesn't change identity across pivots, only its direction /
  // "forward" flag does), so it is computed on-demand instead - see
  // parentArc().
  struct FusedNodeData {
    NodeType subtreeLast;
    NodeType dfsPrev;
  };

  struct Node {
    NodeType parent;
    NodeType successorNum;
    NodeType dfsNext;
    NodeType dfsPrev;
    NodeType subtreeLast;
    bool parentArcPointsUp;
  };

  // Initialize topology only. Supplies, flows and potentials stay in the
  // solver.
  template <typename Orientation>
  void initializeStar(NodeType sources, NodeType targets,
                      Orientation&& pointsUp) {
    const auto count = static_cast<size_t>(sources) + targets;
    assert(count + 1 < std::numeric_limits<NodeType>::max());
    _reset(count + 1);
    _configureBipartite(sources, targets,
                        static_cast<ArcType>(sources) * targets);
    root_ = static_cast<NodeType>(count);
    _setNode(root_, {std::numeric_limits<NodeType>::max(),
                     static_cast<NodeType>(count + 1), 0,
                     static_cast<NodeType>(count - 1),
                     static_cast<NodeType>(count - 1), true});
    for (NodeType nodeId = 0; nodeId < root_; ++nodeId) {
      _setNode(nodeId, {root_, 1, static_cast<NodeType>(nodeId + 1),
                        nodeId == 0 ? root_ : static_cast<NodeType>(nodeId - 1),
                        nodeId, pointsUp(nodeId)});
    }
  }

  struct NodeProxy {
    const BasisTree& tree;
    NodeType id;

    [[nodiscard]] NodeType parent() const noexcept { return tree.parent(id); }
    [[nodiscard]] ArcType parentArc() const noexcept {
      return tree.parentArc(id);
    }
    [[nodiscard]] bool parentArcPointsUp() const noexcept {
      return tree.parentArcPointsUp(id);
    }
  };

  [[nodiscard]] NodeType parent(NodeType nodeId) const noexcept {
    return parentSuccessorNum_[nodeId].parent;
  }
  [[nodiscard]] NodeType dfsNext(NodeType nodeId) const noexcept {
    return thread_[nodeId];
  }
  [[nodiscard]] NodeType dfsPrev(NodeType nodeId) const noexcept {
    return fusedData_[nodeId].dfsPrev;
  }
  [[nodiscard]] NodeType subtreeSize(NodeType nodeId) const noexcept {
    return parentSuccessorNum_[nodeId].succ;
  }
  [[nodiscard]] NodeType subtreeLast(NodeType nodeId) const noexcept {
    return fusedData_[nodeId].subtreeLast;
  }
  [[nodiscard]] bool parentArcPointsUp(NodeType nodeId) const noexcept {
    return forward_[nodeId];
  }

  // Computes the arc connecting `nodeId` to its current parent. Since the
  // underlying graph is a dense (complete) bipartite graph, this arc is
  // determined by the IDs of the node and its parent. An artificial root
  // parent uses the node's artificial arc. Other parents use the unique real
  // arc between the source and target endpoints. This holds true no matter
  // how the tree has been restructured by prior pivots, because pivots only
  // ever reverse the direction along a path of *existing* tree edges -
  // they never change which physical arc connects two adjacent tree nodes.
  [[nodiscard]] ArcType parentArc(NodeType nodeId) const noexcept {
    NodeType parentNode = parent(nodeId);
    if (parentNode == root()) {
      // Artificial arc for node nodeId lives right after the real arcs.
      return realArcNum_ + static_cast<ArcType>(nodeId);
    }
    if (nodeId < numSources_) {
      // nodeId is a source node, parentNode is a target node.
      return static_cast<ArcType>(nodeId) * numTargets_ + (parentNode - numSources_);
    }
    // nodeId is a target node, parentNode is a source node.
    return static_cast<ArcType>(parentNode) * numTargets_ + (nodeId - numSources_);
  }

  [[nodiscard]] NodeType root() const noexcept { return root_; }

  // Child endpoints of the parent arcs, from each endpoint up to (but
  // excluding) the join. The solver reuses both allocations across pivots.
  struct CyclePaths {
    NodeVector source;
    NodeVector target;
  };

  NodeType commonAncestor(NodeType source, NodeType target,
                          CyclePaths* paths = nullptr) const {
    if (paths) {
      paths->source.clear();
      paths->target.clear();
    }
    auto sourceAncestor = source;
    auto targetAncestor = target;
    while (sourceAncestor != targetAncestor) {
      if (subtreeSize(sourceAncestor) < subtreeSize(targetAncestor)) {
        if (paths) paths->source.push_back(sourceAncestor);
        sourceAncestor = parent(sourceAncestor);
      } else {
        if (paths) paths->target.push_back(targetAncestor);
        targetAncestor = parent(targetAncestor);
      }
    }
    return sourceAncestor;
  }

  template <typename Func>
  void traversePath(NodeType start, NodeType limit, Func&& func) const {
    for (NodeType nodeId = start; nodeId != limit; nodeId = parent(nodeId)) {
      func(NodeProxy{*this, nodeId});  // Pass the proxy instead of a raw NodeType
    }
  }

  template <typename Func>
  void traverseSubtree(NodeType root, Func&& func) const {
    traverseSubtree(root, thread_[subtreeLast(root)], std::forward<Func>(func));
  }

  template <typename Func>
  void traverseSubtree(NodeType begin, NodeType end, Func&& func) const {
    for (NodeType nodeId = begin; nodeId != end; nodeId = thread_[nodeId]) {
      // Pass the NodeProxy to keep internals encapsulated
      func(NodeProxy{*this, nodeId});
    }
  }

  struct SubtreeRange {
    NodeType begin;
    NodeType end;
  };

  template <typename Func>
  void traverseRanges(NodeType begin, uint64_t remaining, uint64_t target,
                      uint64_t tolerance, Func&& func) const {
    assert(target > tolerance);
    while (remaining != 0) {
      NodeType end = begin;
      uint64_t count = 0;
      while (count < target && count < remaining) {
        const uint64_t size = subtreeSize(end);
        // Prefer a nearby subtree boundary to descending a long path.
        // A circular interval can finish inside the current subtree.
        if (size > target - count && size <= remaining - count) {
          const uint64_t overshoot = size - (target - count);
          if (target - count <= tolerance && target - count <= overshoot) break;
          if (overshoot > tolerance) {
            end = thread_[end];
            ++count;
            continue;
          }
        }
        if (size > 1 && size <= remaining - count) {
          end = thread_[subtreeLast(end)];
          count += size;
        } else {
          end = thread_[end];
          ++count;
        }
      }
      func(SubtreeRange{begin, end});
      begin = end;
      remaining -= count;
    }
  }

  struct EdgeExchange {
    NodeType attachChild;  // Endpoint inside the detached subtree.
    NodeType newParent;    // Other endpoint of the entering arc.
    NodeType join;
    NodeType leavingChild;  // Child endpoint of the old parent edge.
  };

  void exchangeEdge(const EdgeExchange& change, NodeType enteringSource,
                    const CyclePaths* paths = nullptr) {
    NodeType oldParent, right, last;
    NodeType old_rev_thread = _dfsPrev(change.leavingChild);
    NodeType old_succ_num = _subtreeSize(change.leavingChild);
    NodeType old_last_succ = _subtreeLast(change.leavingChild);

    // Keep restructuring scratch local to this exchange.
    oldParent = _parent(change.leavingChild);

    NodeType dfsTail = _subtreeLast(change.attachChild);
    right = _dfsNext(dfsTail);

    // When the new parent immediately precedes the moved subtree, resume
    // the DFS order after that subtree.
    if (old_rev_thread == change.newParent) {
      last = _dfsNext(_subtreeLast(change.leavingChild));
    } else {
      last = _dfsNext(change.newParent);
    }

    // Update DFS links and parents along the path from the attaching
    // child to the leaving child.
    NodeType stem = change.attachChild;
    _dfsNext(change.newParent) = change.attachChild;
    dirtyRevs_.clear();
    dirtyRevs_.push_back(change.newParent);
    NodeType par_stem = change.newParent;
    while (stem != change.leavingChild) {
      // Insert the next stem node into the dfsNext list
      NodeType new_stem = _parent(stem);
      _dfsNext(dfsTail) = new_stem;
      dirtyRevs_.push_back(dfsTail);

      // Remove the subtree of stem from the dfsNext list
      const NodeType stemPredecessor = _dfsPrev(stem);
      _dfsNext(stemPredecessor) = right;
      _dfsPrev(right) = stemPredecessor;

      // Change the parent node and shift stem nodes
      _parent(stem) = par_stem;
      par_stem = stem;
      stem = new_stem;

      dfsTail = _subtreeLast(stem) == _subtreeLast(par_stem)
                    ? _dfsPrev(par_stem)
                    : _subtreeLast(stem);
      right = _dfsNext(dfsTail);
    }
    _parent(change.leavingChild) = par_stem;
    _dfsNext(dfsTail) = last;
    _dfsPrev(last) = dfsTail;
    _subtreeLast(change.leavingChild) = dfsTail;

    // Reconnect the old DFS predecessor unless it also serves as the new
    // parent at the insertion point.
    if (old_rev_thread != change.newParent) {
      _dfsNext(old_rev_thread) = right;
      _dfsPrev(right) = old_rev_thread;
    }

    // Restore the reverse links for the changed DFS successors.
    for (size_t i{0}; i != dirtyRevs_.size(); ++i) {
      const NodeType changedNode = dirtyRevs_[i];
      _dfsPrev(_dfsNext(changedNode)) = changedNode;
    }

    // Update orientation and subtree metadata along the reversed path.
    NodeType reversedSubtreeSize = 0;
    const NodeType reversedSubtreeLast = _subtreeLast(change.leavingChild);
    NodeType pathNode = change.leavingChild;
    while (pathNode != change.attachChild) {
      const NodeType parentOnReversedPath = _parent(pathNode);
      _parentArcPointsUp(pathNode) = !_parentArcPointsUp(parentOnReversedPath);
      reversedSubtreeSize +=
          _subtreeSize(pathNode) - _subtreeSize(parentOnReversedPath);
      _subtreeSize(pathNode) = reversedSubtreeSize;
      _subtreeLast(parentOnReversedPath) = reversedSubtreeLast;
      pathNode = parentOnReversedPath;
    }
    _parentArcPointsUp(change.attachChild) =
        (change.attachChild == enteringSource);
    _subtreeSize(change.attachChild) = old_succ_num;

    // Set the limits for repairing subtree ends on both paths to the root.
    NodeType up_limit_in = std::numeric_limits<NodeType>::max();
    NodeType up_limit_out = std::numeric_limits<NodeType>::max();
    if (_subtreeLast(change.join) == change.newParent) {
      up_limit_out = change.join;
    } else {
      up_limit_in = change.join;
    }

    // Repair subtree ends above the new parent.
    for (NodeType ancestor = change.newParent;
         ancestor != up_limit_in && _subtreeLast(ancestor) == change.newParent;
         ancestor = _parent(ancestor)) {
      _subtreeLast(ancestor) = _subtreeLast(change.leavingChild);
    }
    // Repair subtree ends above the old parent.
    if (change.join != old_rev_thread && change.newParent != old_rev_thread) {
      for (NodeType ancestor = oldParent;
           ancestor != up_limit_out && _subtreeLast(ancestor) == old_last_succ;
           ancestor = _parent(ancestor)) {
        _subtreeLast(ancestor) = old_rev_thread;
      }
    } else {
      for (NodeType ancestor = oldParent;
           ancestor != up_limit_out && _subtreeLast(ancestor) == old_last_succ;
           ancestor = _parent(ancestor)) {
        _subtreeLast(ancestor) = _subtreeLast(change.leavingChild);
      }
    }

    // Only the ancestors above the cut change size on the detached side.
    if (paths) {
      const bool fromSource = change.attachChild == enteringSource;
      const auto& grow = fromSource ? paths->target : paths->source;
      const auto& shrink = fromSource ? paths->source : paths->target;
      for (const auto id : grow) _subtreeSize(id) += old_succ_num;
      auto cut = std::find(shrink.begin(), shrink.end(), change.leavingChild);
      assert(cut != shrink.end());
      for (++cut; cut != shrink.end(); ++cut) _subtreeSize(*cut) -= old_succ_num;
      return;
    }

    // Add the moved subtree's size on the new path to the join.
    for (NodeType ancestor = change.newParent; ancestor != change.join;
         ancestor = _parent(ancestor)) {
      _subtreeSize(ancestor) += old_succ_num;
    }
    // Subtract the moved subtree's size on the old path to the join.
    for (NodeType ancestor = oldParent; ancestor != change.join;
         ancestor = _parent(ancestor)) {
      _subtreeSize(ancestor) -= old_succ_num;
    }
  }

 private:
  void _setNode(size_t id, Node node) {
    _parent(id) = node.parent;
    _dfsNext(id) = node.dfsNext;
    _dfsPrev(id) = node.dfsPrev;
    _subtreeSize(id) = node.successorNum;
    _subtreeLast(id) = node.subtreeLast;
    _parentArcPointsUp(id) = node.parentArcPointsUp;
  }

  // Record the partition sizes and real arc count used by parentArc().
  // Initialize these immediately after resetting the tree storage.
  void _configureBipartite(NodeType numSources, NodeType numTargets, ArcType realArcNum) {
    numSources_ = numSources;
    numTargets_ = numTargets;
    realArcNum_ = realArcNum;
  }

  // Field Modifiers
  [[nodiscard]] NodeType& _parent(NodeType nodeId) noexcept {
    return parentSuccessorNum_[nodeId].parent;
  }
  [[nodiscard]] NodeType& _dfsNext(NodeType nodeId) noexcept { return thread_[nodeId]; }
  [[nodiscard]] NodeType& _dfsPrev(NodeType nodeId) noexcept {
    return fusedData_[nodeId].dfsPrev;
  }
  [[nodiscard]] NodeType& _subtreeSize(NodeType nodeId) noexcept {
    return parentSuccessorNum_[nodeId].succ;
  }
  [[nodiscard]] NodeType& _subtreeLast(NodeType nodeId) noexcept {
    return fusedData_[nodeId].subtreeLast;
  }
  [[nodiscard]] char& _parentArcPointsUp(NodeType nodeId) noexcept {
    return forward_[nodeId];
  }
  void _reset(size_t num_nodes) {
    parentSuccessorNum_.resize(num_nodes);
    fusedData_.resize(num_nodes);
    thread_.resize(num_nodes);
    forward_.resize(num_nodes);
  }

 private:
  struct ParentSuccNum {
    NodeType parent;
    NodeType succ;
  };

  std::vector<ParentSuccNum> parentSuccessorNum_{};
  std::vector<FusedNodeData> fusedData_{};
  std::vector<NodeType> thread_{};
  std::vector<char> forward_{};
  NodeType root_{};
  // Bipartite-graph dimensions/arc-count, used to compute parentArc() on
  // demand.
  NodeType numSources_{};
  NodeType numTargets_{};
  ArcType realArcNum_{};

  // Helper vector for pivot method only
  NodeVector dirtyRevs_{};
};

}  // namespace fastest_ot
