/* -*- mode: C++; indent-tabs-mode: nil; -*-
 *
 * This file has been adapted by Nicolas Bonneel (2013),
 * from full_graph.h from LEMON, a generic C++ optimization library,
 * to implement a lightweight fully connected bipartite graph. A previous
 * version of this file is used as part of the Displacement Interpolation
 * project,
 * Web: http://www.cs.ubc.ca/labs/imager/tr/2011/DisplacementInterpolation/
 *
 *
 **** Original file Copyright Notice :
 * Copyright (C) 2003-2010
 * Egervary Jeno Kombinatorikus Optimalizalasi Kutatocsoport
 * (Egervary Research Group on Combinatorial Optimization, EGRES).
 *
 * Permission to use, modify and distribute this software is granted
 * provided that this copyright notice appears in all copies. For
 * precise terms see the accompanying LICENSE file.
 *
 * This software is provided "AS IS" with no warranty of any kind,
 * express or implied, and with no claim as to its suitability for any
 * purpose.
 *
 */

#pragma once

#include <cstdint>

///\ingroup graphs
///\file
///\brief FullBipartiteDigraph and FullBipartiteGraph classes.

namespace fastest_ot {
template <typename NodeType, typename ArcType>
class FullBipartiteDigraphBase {
 public:
  typedef FullBipartiteDigraphBase Digraph;
  typedef NodeType Node;
  typedef ArcType Arc;

  static constexpr NodeType INVALID_NODE = std::numeric_limits<NodeType>::max();
  static constexpr ArcType INVALID_ARC = std::numeric_limits<ArcType>::max();

  [[nodiscard]] static constexpr NodeType invalidNode() { return INVALID_NODE; }
  [[nodiscard]] static constexpr ArcType invalidArc() { return INVALID_ARC; }

 protected:
  uint32_t _node_num;
  uint64_t _arc_num;

  FullBipartiteDigraphBase() {}

  void construct(Node numSources, Node numTargets) {
    _node_num = numSources + numTargets;
    _arc_num = (Arc)numSources * (Arc)numTargets;
    _n1 = numSources;
    _n2 = numTargets;
  }

 public:
  Node _n1, _n2;

  Node operator()(uint32_t nodeIdx) const { return Node(nodeIdx); }
  static uint32_t index(const Node &node) { return node; }

  Arc arc(const Node &srcNode, const Node &tgtNode) const {
    if (srcNode < _n1 && tgtNode >= _n1)
      return Arc((uint64_t)srcNode * (uint64_t)_n2 + (uint64_t)(tgtNode - _n1));
    return INVALID_ARC;
  }

  Node nodeNum() const { return _node_num; }
  Arc arcNum() const { return _arc_num; }

  Node maxNodeId() const { return _node_num - 1; }
  Arc maxArcId() const { return _arc_num - 1; }

  Node source(Arc arc) const { return arc / _n2; }
  Node target(Arc arc) const { return (arc % _n2) + _n1; }

  static Node nodeId(Node node) { return node; }
  static Arc arcId(Arc arc) { return arc; }

  static Node nodeFromId(uint32_t id) { return Node(id); }
  static Arc arcFromId(uint64_t id) { return Arc(id); }

  Arc findArc(Node srcNode, Node tgtNode, Arc previousArc = INVALID_ARC) const {
    return previousArc == INVALID_ARC ? arc(srcNode, tgtNode) : INVALID_ARC;
  }

  void firstNode(Node &node) const { node = 0; }

  void nextNode(Node &node) const {
    ++node;
    if (node >= nodeNum()) node = INVALID_NODE;
  }

  void firstArc(Arc &arc) const { arc = 0; }

  void nextArc(Arc &arc) const {
    ++arc;
    if (arc >= _arc_num) arc = INVALID_ARC;
  }

  bool isValidNode(NodeType node) const {
    return node >= 0 && node < nodeNum();
  }

  bool isValidArc(ArcType arc) const { return arc >= 0 && arc < _arc_num; }

  void firstOut(Arc &arc, const Node &node) const {
    if (node >= _n1)
      arc = INVALID_ARC;
    else
      arc = node * _n2;
  }

  void nextOut(Arc &arc) const {
    ++arc;
    if (arc % _n2 == 0) arc = INVALID_ARC;
  }

  void firstIn(Arc &arc, const Node &node) const {
    if (node < _n1)
      arc = INVALID_ARC;
    else
      arc = node - _n1;
  }

  void nextIn(Arc &arc) const {
    arc += _n2;
    if (arc >= _arc_num) arc = INVALID_ARC;
  }
};

/// \ingroup graphs
///
/// \brief A directed full graph class.
///
/// FullBipartiteDigraph is a simple and fast implementation of directed full
/// (complete) graphs. It contains an arc from each node to each node
/// (including a loop for each node), therefore the number of arcs
/// is the square of the number of nodes.
/// This class is completely static and it needs constant memory space.
/// Thus you can neither add nor delete nodes or arcs, however
/// the structure can be resized using resize().
///
/// This type fully conforms to the \ref concepts::Digraph "Digraph concept".
/// Most of its member functions and nested classes are documented
/// only in the concept class.
///
/// This class provides constant time counting for nodes and arcs.
///
/// \note FullBipartiteDigraph and FullBipartiteGraph classes are very similar,
/// but there are two differences. While this class conforms only
/// to the \ref concepts::Digraph "Digraph" concept, FullBipartiteGraph
/// conforms to the \ref concepts::Graph "Graph" concept,
/// moreover FullBipartiteGraph does not contain a loop for each
/// node as this class does.
///
/// \sa FullBipartiteGraph
template <typename Node, typename Arc>
class FullBipartiteDigraph : public FullBipartiteDigraphBase<Node, Arc> {
  typedef FullBipartiteDigraphBase<Node, Arc> Parent;

 public:
  /// \brief Default constructor.
  ///
  /// Default constructor. The number of nodes and arcs will be zero.
  FullBipartiteDigraph() { this->construct(0, 0); }

  /// \brief Constructor
  ///
  /// Constructor.
  /// \param numSources The number of source nodes.
  /// \param numTargets The number of target nodes.
  FullBipartiteDigraph(uint32_t numSources, uint32_t numTargets) {
    this->construct(numSources, numTargets);
  }

  /// \brief Returns the node with the given index.
  ///
  /// Returns the node with the given index. Since this structure is
  /// completely static, the nodes can be indexed with integers from
  /// the range <tt>[0..nodeNum()-1]</tt>.
  /// The index of a node is the same as its ID.
  /// \sa index()
  Node operator()(uint32_t nodeIdx) const {
    return Parent::operator()(nodeIdx);
  }

  /// \brief Returns the index of the given node.
  ///
  /// Returns the index of the given node. Since this structure is
  /// completely static, the nodes can be indexed with integers from
  /// the range <tt>[0..nodeNum()-1]</tt>.
  /// The index of a node is the same as its ID.
  /// \sa operator()()
  static uint32_t index(const Node &node) { return Parent::index(node); }

  /// \brief Returns the arc connecting the given nodes.
  ///
  /// Returns the arc connecting the given nodes.
  /*Arc arc(Node u, Node v) const {
    return Parent::arc(u, v);
  }*/

  /// \brief Number of nodes.
  uint32_t nodeNum() const { return Parent::nodeNum(); }
  /// \brief Number of arcs.
  uint64_t arcNum() const { return Parent::arcNum(); }
};
}  // namespace fastest_ot
