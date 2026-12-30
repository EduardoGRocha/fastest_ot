/* -*- mode: C++; indent-tabs-mode: nil; -*-
 * This file was forked from PythonOT (POT), which was forked from Nicolas
 * Bonnel's code. The code was modernized and optimized by Eduardo Rocha. The
 * base POT version can be find at: https://github.com/PythonOT/POT
 *
 *
 **** (Second) file Copyright Notice :
 *
 *
 * This file has been adapted by Nicolas Bonneel (2013),
 * from network_simplex.h from LEMON, a generic C++ optimization library,
 * to implement a lightweight network simplex for mass transport, more
 * memory efficient that the original file. A previous version of this file
 * is used as part of the Displacement Interpolation project,
 * Web: http://www.cs.ubc.ca/labs/imager/tr/2011/DisplacementInterpolation/
 *
 *
 **** Original file Copyright Notice :
 *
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

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <queue>
#include <stack>
#include <string>
#include <vector>

#include "aligned_allocator.h"
#include "compiler.h"
#include "basis_tree.h"
#include "cost_provider.h"
#include "dense_bipartite_layout.h"
#include "entering_arc_search.h"
#include "thirdparty/emhash/hash_table5.hpp"
#include "thread_pool.h"
#include "timers.h"
#include "tree_arc_index.h"

namespace fastest_ot {

struct SolverOptions {
  bool shiftSmallerSide = false;
  bool earlyExitZeroFlow = false;
  std::optional<uint32_t> sparsePricingMultiplier = std::nullopt;
};

// Primal network simplex specialized for balanced, dense, uncapacitated OT.
// GR remains a source/target-count adapter for existing C++ callers; internal
// operations use DenseBipartiteLayout and never dispatch through graph methods.
template <typename GR, typename FlowType = double, typename CostType = FlowType,
          typename NodesType = short int, typename ArcsType = int32_t>
class DenseNetworkSimplex {
  static constexpr CostType SUPPLY_EPSILON = 1e-8;
  static constexpr uint64_t kMinParallelPotentialNodes = 16'384;
  static constexpr uint64_t kPotentialRangeSize = 4'096;

  static constexpr FlowType MAX_FLOW = std::numeric_limits<FlowType>::max();
  /** Constant for infinite upper bounds (capacities). */
  static constexpr FlowType INF_FLOW =
      std::numeric_limits<FlowType>::has_infinity
          ? std::numeric_limits<FlowType>::infinity()
          : MAX_FLOW;

  using Layout = DenseBipartiteLayout<NodesType, ArcsType>;
  using NodeEndpoints = typename Layout::NodeEndpoints;

  using BasisTreeType = BasisTree<NodesType, ArcsType>;

  using ArcVector = std::vector<ArcsType>;
  using ValueVector = std::vector<FlowType>;
  using CostVector = std::vector<CostType, AlignedAllocator<CostType, 64>>;
  using BoolVector = std::vector<char>;
  using NodeEndpointsVector = std::vector<NodeEndpoints>;

  using PotentialRange = typename BasisTree<NodesType, ArcsType>::SubtreeRange;

 public:
  /**
   * \brief Problem type constants for the \c run() function.
   *
   * Enum type containing the problem type constants that can be
   * returned by the \ref run() function of the algorithm.
   */
  enum ProblemType {
    /** The problem has no feasible solution (flow). */
    INFEASIBLE,
    /**
     * The problem has optimal solution (i.e. it is feasible and
     * bounded), and the algorithm has found optimal flow and node
     * potentials (primal and dual solutions).
     */
    OPTIMAL,
    /**
     * The objective function of the problem is unbounded, i.e.
     * there is a directed cycle having negative total cost and
     * infinite upper bound.
     */
    UNBOUNDED,
    /** The maximum number of iteration has been reached */
    MAX_ITER_REACHED
  };

  /**
   * \brief Constructor.
   *
   * Constructs and fully initializes the solver. Allocates internal storage,
   * applies supply values, builds the initial spanning tree, and performs
   * heuristic warm-start pivots. After construction the only valid action is
   * to call run().
   *
   * \param sources      Supply values for the n1 source nodes (size:
   * graph._n1).
   * \param targets      Supply values for the n2 target nodes (size:
   * graph._n2).
   *                     Negative values represent demand; negation is the
   *                     caller's responsibility.
   * \param costs    Borrowed row-major matrix of size n1 * n2.
   *                  The caller keeps its storage alive for the solver.
   */
  DenseNetworkSimplex(const GR graph, const double* sources,
                      const double* targets, const double* costs,
                      SolverOptions options = {})
      : DenseNetworkSimplex(graph, sources, targets,
                            CostProvider::FromMatrix(costs, graph._n1,
                                                     graph._n2), options) {}

  /** Construct a lazy solver with shared ownership of the cost kernel. */
  DenseNetworkSimplex(const GR graph, const double* sources,
                      const double* targets, std::shared_ptr<CostKernel> kernel,
                      SolverOptions options = {})
      : DenseNetworkSimplex(graph, sources, targets,
                            CostProvider::FromKernel(std::move(kernel),
                                                     graph._n1, graph._n2), options) {}

  DenseNetworkSimplex(const GR graph, const double* sources,
                      const double* targets, CostProvider provider,
                      SolverOptions options = {})
      : layout_(graph._n1, graph._n2),
        costProvider_(std::move(provider)),
        options_(options) {
    if (costProvider_.numSources() != layout_.numSources() ||
        costProvider_.numTargets() != layout_.numTargets()) {
      throw std::invalid_argument(
          "cost dimensions must match source/target counts");
    }
    if (options_.sparsePricingMultiplier) {
      if (!costProvider_.sparse())
        throw std::invalid_argument("sparse_pricing_multiplier requires CSR costs");
      if (*options_.sparsePricingMultiplier == 0)
        throw std::invalid_argument("sparse_pricing_multiplier must be positive");
    }
    if (!sources || !targets) {
      throw std::invalid_argument("source and target buffers must not be null");
    }
    AggTimer t_init(INIT);
    _allocateState();

    // Populate supply values; negation of targets is the caller's
    // responsibility
    for (NodesType i = 0; i < layout_.numSources(); ++i) {
      if (!std::isfinite(sources[i]) || sources[i] < 0) {
        throw std::invalid_argument(
            "source weights must be finite and nonnegative");
      }
      supplies_[i] = static_cast<FlowType>(sources[i]);
    }
    for (NodesType i = 0; i < layout_.numTargets(); ++i) {
      if (!std::isfinite(targets[i]) || targets[i] > 0) {
        throw std::invalid_argument(
            "target supplies must be finite and nonpositive");
      }
      supplies_[layout_.numSources() + i] = static_cast<FlowType>(targets[i]);
    }

    // Initialize spanning tree, artificial arcs, and node potentials
    _initialize();

    ArcsType lastWarmStartArc{};
    // Heuristic warm-start pivots
    {
      AggTimer t(INITIAL_PIVOTS);
      if (!_warmStart(lastWarmStartArc)) {
        status = UNBOUNDED;
      }
    }

    enteringArcSearch_.emplace(layout_.numSources(), layout_.numTargets(),
                               realArcCount_, potentials_.data(), costProvider_,
                               &arcIndex_, threadPool_,
                               options_.sparsePricingMultiplier);
    // Preserve the existing initial cursor choice for lazy costs.
    if (costProvider_.needsScratch())
      enteringArcSearch_->resetSearch(lastWarmStartArc);
  }

 private:
  const Layout layout_;

  using EnteringArcSearch =
      ParallelEnteringArcSearch<NodesType, ArcsType, CostType>;
  // One pool serves warm start, pricing, and potential updates. It outlives
  // the search that borrows it.
  CostThreadPool threadPool_;
  std::optional<EnteringArcSearch> enteringArcSearch_;

  ArcsType endArc_{};
  ArcsType realArcCount_{};

  // Parameters of the problem
  CostProvider costProvider_;
  const SolverOptions options_;
  std::optional<CostType> maxCost_{std::nullopt};

  // Solver status: tracks construction success and convergence state.
  // After successful construction: MAX_ITER_REACHED (ready to run).
  // Invalid inputs throw; an unbounded warm start records UNBOUNDED.
  // After run() converges: OPTIMAL or INFEASIBLE.
  // Once finalized, run() returns immediately without re-executing.
  ProblemType status{MAX_ITER_REACHED};
  uint64_t pivotCount_ = 0;

  NodeEndpointsVector artificialEndpoints_{};
  CostVector artificialCosts_{};
  ValueVector supplies_{};
  emhash5::HashMap<ArcsType, FlowType> flows_{};
  CostVector potentials_{};

  /**
   * Per-source index of in-tree arcs. Replaces the dense StateVector:
   *  - arc in index: tree arc
   *  - arc not in index: zero-bound pivot candidate
   * Maintained on every pivot by _updateMembership().
   */
  TreeArcIndex<ArcsType> arcIndex_{};

  BasisTreeType basisTree_{};
  typename BasisTreeType::CyclePaths cyclePaths_;

  struct EnteringArc {
    ArcsType id;
    NodeEndpoints endpoints;
  };
  struct PivotPlan {
    EnteringArc entering;
    typename BasisTreeType::EdgeExchange exchange{};
    FlowType amount{};
  };

  NodeEndpoints _arcEndpoints(const ArcsType& arc) const {
    if (arc < layout_.realArcCount()) return layout_.endpoints(arc);
    // Artificial arc, read from artificialEndpoints_ vector
    return artificialEndpoints_[arc - layout_.realArcCount()];
  }

  FlowType _getFlow(ArcsType arc) const {
    if (auto it{flows_.find(arc)}; it != flows_.end()) {
      return it->second;
    }
    return 0;
  }

  void _setFlow(ArcsType arc, FlowType val) {
    if (val == 0) {
      flows_.erase(arc);
    } else {
      flows_[arc] = val;
    }
  }

  void _addFlow(ArcsType arc, FlowType delta) {
    if (delta == 0) {
      return;
    }

    FlowType new_val = _getFlow(arc) + delta;
    if (new_val == 0) {
      flows_.erase(arc);
    } else {
      flows_[arc] = new_val;
    }
  }

 public:
  /**
   * @brief Run the simplex algorithm for at most @p max_iters pivot iterations.
   *
   * Executes the main network simplex pivot loop. Can be called multiple times
   * to resume after a `MAX_ITER_REACHED` result, allowing the caller to
   * interleave convergence checks, time limits, or cost-delta tests between
   * batches of iterations.
   *
   * @param max_iters  Maximum pivot iterations for this call (0 = run to
   * completion).
   *
   * @return `OPTIMAL` when converged (idempotent on repeated calls after
   * convergence), `INFEASIBLE` / `UNBOUNDED` on problem errors, or
   * `MAX_ITER_REACHED` when the budget is exhausted without convergence.
   */
  ProblemType run(uint64_t max_iters = 0) {
    // If problem initialization failed or already finalized, return status
    if (status != MAX_ITER_REACHED) return status;

    uint64_t iters_done = 0;
    while (max_iters == 0 || iters_done < max_iters) {
      std::optional<ArcsType> entering;
      {
        AggTimer t(ENTERING);
        entering = enteringArcSearch_->findEnteringArc();
      }
      if (!entering) {
        _finalize();
        return status;
      }
      if (!_performPivot(*entering)) {
        status = UNBOUNDED;
        return status;
      }

      ++iters_done;
    }
    return MAX_ITER_REACHED;
  }

  // Cumulative successful pivots, including heuristic initialization.
  [[nodiscard]] uint64_t pivotCount() const noexcept { return pivotCount_; }

  /** @brief Return the total cost of the found flow. Complexity O(N + M). */
  CostType totalCost() const {
    CostType c = 0;
    for (const auto& e : flows_) {
      c += e.second * _arcCost(e.first);
    }
    return c;
  }

  /** @brief Return the flow on the given arc. */
  FlowType flow(const ArcsType& arc) const { return _getFlow(arc); }

  /** Visit the stored nonzero flows on real arcs. */
  template <typename Fn>
  void forEachNonzeroFlow(Fn&& fn) const {
    for (const auto& entry : flows_) {
      if (entry.first < realArcCount_) fn(entry.first, entry.second);
    }
  }

  /** @brief Copy flow values into a map. */
  template <typename FlowMap>
  void flowMap(FlowMap& map) const {
    for (ArcsType arc = 0; arc < layout_.realArcCount(); ++arc) {
      map.set(arc, _getFlow(arc));
    }
  }

  /** \brief Return the potential (dual value) of the given node. */
  CostType potential(const NodesType& n) const { return potentials_[n]; }

  /** \brief Copy potential values into a map. */
  template <typename PotentialMap>
  void potentialMap(PotentialMap& map) const {
    for (NodesType node = 0; node < layout_.nodeCount(); ++node) {
      map.set(node, potentials_[node]);
    }
  }

 private:
  CostType _maxCostBound() {
    Timer t{"MaxCost"};
    if (!maxCost_) {
      maxCost_ = _computeMaxCost();
    }

    return *maxCost_;
  }

  CostType _computeMaxCost() { return costProvider_.maxCostBound(); }

  CostType _arcCost(ArcsType arc_id) const {
    if (arc_id >= layout_.realArcCount())
      return artificialCosts_[arc_id - layout_.realArcCount()];
    return costProvider_.arcCost(arc_id);
  }

  /** Called once from the constructor before supply values are applied. */
  void _allocateState() {
    int allNodeNum = layout_.nodeCount() + 1;
    ArcsType artificialArcsNum = layout_.nodeCount();

    // Build the per-source arc index. Artificial arcs (>=
    // layout_.realArcCount()) are stored in the flat _artificial vector inside
    // TreeArcIndex.
    arcIndex_ = TreeArcIndex<ArcsType>(
        layout_.numSources(), layout_.realArcCount(), layout_.numTargets(),
        static_cast<ArcsType>(artificialArcsNum));

    artificialEndpoints_.resize(artificialArcsNum);
    artificialCosts_.resize(artificialArcsNum);
    supplies_.resize(allNodeNum);
    potentials_.resize(allNodeNum);
    std::fill_n(supplies_.begin(), layout_.nodeCount(), FlowType(0));
  }

  /**
   * Post-convergence: check feasibility of artificial arc flows and shift
   * potentials to satisfy the GEQ/LEQ optimality conditions.
   * Called at most once per solver instance, enforced by run() logic.
   */
  void _finalize() {
    status = OPTIMAL;

    {
      AggTimer t(FEASIBLE);
      for (ArcsType artificialArc{realArcCount_}; artificialArc != endArc_;
           ++artificialArc) {
        FlowType f = _getFlow(artificialArc);
        if (f != 0) {
          if (std::abs(f) > SUPPLY_EPSILON) {
            status = INFEASIBLE;
            AggTimer::dump();
            return;
          }
          _setFlow(artificialArc, 0);
        }
      }
    }

    {
      AggTimer t(SHIFT);

      // Supply assumed to be equal to demand (GEQ in previous LEMON code)
      CostType max_pot = -std::numeric_limits<CostType>::max();
      for (ArcsType i = 0; i != layout_.nodeCount(); ++i)
        if (potentials_[i] > max_pot) max_pot = potentials_[i];
      if (max_pot > 0)
        for (ArcsType i = 0; i != layout_.nodeCount(); ++i)
          potentials_[i] -= max_pot;
    }

    AggTimer::dump();
  }

  // Initialize internal data structures
  void _initialize() {
    FlowType sumSupplies = 0;
    for (int i = 0; i != layout_.nodeCount(); ++i) {
      sumSupplies += supplies_[i];
    }
    if (!std::isfinite(sumSupplies)) {
      throw std::invalid_argument("total supply and demand must be finite");
    }
    if (std::abs(sumSupplies) > SUPPLY_EPSILON) {
      const auto sourceMass = std::accumulate(
          supplies_.begin(), supplies_.begin() + layout_.numSources(),
          FlowType{0});
      const auto targetMass = -std::accumulate(
          supplies_.begin() + layout_.numSources(),
          supplies_.begin() + layout_.nodeCount(), FlowType{0});
      throw std::invalid_argument(
          "unbalanced transport is not supported: source mass=" +
          std::to_string(sourceMass) +
          ", target mass=" + std::to_string(targetMass));
    }

    CostType ARTIFICIAL_COST;
    if (std::numeric_limits<CostType>::is_exact) {
      ARTIFICIAL_COST = std::numeric_limits<CostType>::max() / 2 + 1;
    } else {
      // Prefer precomputed max to avoid rescans on repeated runs
      ARTIFICIAL_COST = (_maxCostBound() + 1) * layout_.nodeCount();
    }

    Timer t{"Init tree"};
    // Set data for the artificial root node
    auto rootNode = layout_.nodeCount();
    supplies_[rootNode] = 0;
    potentials_[rootNode] = 0;
    basisTree_.initializeStar(
        layout_.numSources(), layout_.numTargets(),
        [&](NodesType node) { return supplies_[node] >= 0; });

    // Add artificial arcs and initialize the spanning tree data structure
    if (!std::isfinite(ARTIFICIAL_COST)) {
      throw std::invalid_argument("max_cost overflows artificial arc costs");
    }
    _initializeArtificialBasis(rootNode, ARTIFICIAL_COST);
  }

  void _initializeArtificialBasis(NodesType rootNode, CostType artificialCost) {
    // The artificial basis satisfies the equality constraints on supplies.
    realArcCount_ = layout_.realArcCount();
    endArc_ = layout_.realArcCount() + rootNode;
    ArcsType artificialArc{layout_.realArcCount()};
    for (NodesType node = 0; node != rootNode; ++node, ++artificialArc) {
      auto pointsToRoot = supplies_[node] >= 0;
      arcIndex_.insertTreeArc(artificialArc);
      // Supply-side nodes start at zero potential; demand-side nodes start
      // at the artificial penalty, matching the existing initialization.
      if (pointsToRoot) {
        potentials_[node] = 0;
        artificialEndpoints_[artificialArc - layout_.realArcCount()] = {
            node, rootNode};
        _setFlow(artificialArc, supplies_[node]);
      } else {
        potentials_[node] = artificialCost;
        artificialEndpoints_[artificialArc - layout_.realArcCount()] = {
            rootNode, node};
        _setFlow(artificialArc, -supplies_[node]);
      }
    }
  }

  // The only owner of the basis-update sequence, shared by initialization and
  // normal iterations. Physical endpoints are decoded once for the whole pivot.
  bool _performPivot(ArcsType enteringId) {
    auto* paths = options_.earlyExitZeroFlow ? &cyclePaths_ : nullptr;
    PivotPlan plan{{enteringId, _arcEndpoints(enteringId)}};
    {
      AggTimer timer(JOIN);
      plan.exchange.join = basisTree_.commonAncestor(
          plan.entering.endpoints.sourceNode, plan.entering.endpoints.targetNode,
          paths);
    }
    {
      AggTimer timer(LEAVING);
      _selectLeavingArc(plan);
    }
    if (plan.amount >= MAX_FLOW) return false;
    {
      AggTimer timer(FLOW);
      _augmentCycle(plan);
      _updateMembership(plan);
    }

    {
      AggTimer timer(TREE);
      basisTree_.exchangeEdge(plan.exchange, plan.entering.endpoints.sourceNode,
                              paths);
    }
    {
      AggTimer timer(POTENTIAL);
      _shiftPotentials(plan);
    }

    ++pivotCount_;
    return true;
  }

  void _selectLeavingArc(PivotPlan& plan) {
    auto [first, second]{plan.entering.endpoints};
    plan.amount = INF_FLOW;
    bool fromSource = false;
    if (options_.earlyExitZeroFlow) {
      fromSource = _scanCachedCycle(plan);
    } else {
      basisTree_.traversePath(first, plan.exchange.join, [&](const auto& node) {
        if (!node.parentArcPointsUp()) return;
        const auto flow = _getFlow(node.parentArc());
        if (flow < plan.amount) {
          plan.amount = flow;
          plan.exchange.leavingChild = node.id;
          fromSource = true;
        }
      });
      basisTree_.traversePath(second, plan.exchange.join, [&](const auto& node) {
        if (node.parentArcPointsUp()) return;
        const auto flow = _getFlow(node.parentArc());
        if (flow <= plan.amount) {
          plan.amount = flow;
          plan.exchange.leavingChild = node.id;
          fromSource = false;
        }
      });
    }
    plan.exchange.attachChild = fromSource ? first : second;
    plan.exchange.newParent = fromSource ? second : first;
  }

  bool _scanCachedCycle(PivotPlan& plan) const {
    // Cunningham tie order: from the join down to the target, then from
    // the source up to the join. This is equivalent to taking the last
    // minimum on the target path and the first on the source path.
    const auto scan = [&](auto it, auto end, bool pointsUp) {
      for (; it != end; ++it) {
        const auto node = *it;
        if (basisTree_.parentArcPointsUp(node) != pointsUp) continue;
        const auto flow = _getFlow(basisTree_.parentArc(node));
        if (flow < plan.amount) {
          plan.amount = flow;
          plan.exchange.leavingChild = node;
          // All lower bounds are zero. No later arc can beat this one.
          if (flow == 0) break;
        }
      }
    };
    scan(cyclePaths_.target.rbegin(), cyclePaths_.target.rend(), false);
    const auto targetMinimum = plan.amount;
    if (targetMinimum > 0) {
      scan(cyclePaths_.source.begin(), cyclePaths_.source.end(), true);
    }

    return plan.amount < targetMinimum;
  }

  // Augment flows only. Tree membership is updated separately.
  void _augmentCycle(const PivotPlan& plan) {
    // Every entering non-tree arc is at its zero lower bound.
    if (plan.amount > 0) {
      FlowType val = plan.amount;
      _addFlow(plan.entering.id, val);
      if (!options_.earlyExitZeroFlow) {
        const auto [src, tgt]{plan.entering.endpoints};
        basisTree_.traversePath(src, plan.exchange.join, [&](const auto& node) {
          _addFlow(node.parentArc(), node.parentArcPointsUp() ? -val : val);
        });
        basisTree_.traversePath(tgt, plan.exchange.join, [&](const auto& node) {
          _addFlow(node.parentArc(), node.parentArcPointsUp() ? val : -val);
        });
        return;
      }
      for (auto node : cyclePaths_.source) {
        _addFlow(basisTree_.parentArc(node),
                 basisTree_.parentArcPointsUp(node) ? -val : val);
      }
      for (auto node : cyclePaths_.target) {
        _addFlow(basisTree_.parentArc(node),
                 basisTree_.parentArcPointsUp(node) ? val : -val);
      }
    }
  }

  void _updateMembership(const PivotPlan& plan) {
    const auto leavingArc = basisTree_.parentArc(plan.exchange.leavingChild);
    if (_getFlow(leavingArc) != 0) {
      throw std::logic_error(
          "leaving arc must have zero flow in the uncapacitated solver");
    }
    arcIndex_.insertTreeArc(plan.entering.id);
    arcIndex_.eraseTreeArc(leavingArc);
    if (costProvider_.sparse() && enteringArcSearch_) {
      enteringArcSearch_->onSparseTreeInsert(plan.entering.id);
      enteringArcSearch_->onSparseTreeErase(leavingArc);
    }
  }

  void _shiftPotentials(const PivotPlan& plan) {
    auto potentialDelta{potentials_[plan.exchange.newParent] -
                        potentials_[plan.exchange.attachChild]};
    auto cost{_arcCost(basisTree_.parentArc(plan.exchange.attachChild))};
    CostType sigma = basisTree_.parentArcPointsUp(plan.exchange.attachChild)
                         ? potentialDelta - cost
                         : potentialDelta + cost;
    const auto root = plan.exchange.attachChild;
    const uint64_t size = basisTree_.subtreeSize(root);
    const uint64_t total = static_cast<uint64_t>(layout_.nodeCount()) + 1;
    // Large artificial-arc shifts can erase significant digits in real costs.
    const bool opposite = options_.shiftSmallerSide && size > total / 2 &&
                          maxCost_ && std::abs(sigma) <= *maxCost_ + 1;
    const auto after = basisTree_.dfsNext(basisTree_.subtreeLast(root));
    const auto begin = opposite ? after : root;
    const auto end = opposite ? root : after;
    const uint64_t subtreeSize = opposite ? total - size : size;
    if (opposite) sigma = -sigma;
    const auto addPotential = [&](const auto& node) { potentials_[node.id] += sigma; };

    const uint64_t maxRanges =
        std::min<uint64_t>(static_cast<uint64_t>(threadPool_.numThreads()) * 2,
                           subtreeSize / kPotentialRangeSize);
    if (subtreeSize >= kMinParallelPotentialNodes && maxRanges > 1) {
      const auto produceRanges = [&](auto publish) {
        basisTree_.traverseRanges(begin, subtreeSize, kPotentialRangeSize,
                                  kPotentialRangeSize / 4, publish);
      };
      const auto applyRange = [&](const PotentialRange& range) {
        basisTree_.traverseSubtree(range.begin, range.end, addPotential);
      };
      threadPool_.dispatchDynamic<PotentialRange>(
          static_cast<uint32_t>(maxRanges - 1), produceRanges, applyRange);
      return;
    }
    basisTree_.traverseSubtree(begin, end, addPotential);
  }

  // Heuristic initial pivots
  bool _warmStart(ArcsType& lastArc) {
    Timer timer{"Part1"};
    FlowType supply;
    FlowType totalSupply = 0;
    std::vector<NodesType> supplyNodes, demandNodes;

    // Direct array scan – avoids graph iterator overhead (firstNode/nextNode
    // are effectively ++node with a range check, but skipping the indirection
    // lets the compiler hoist the bound check and auto-vectorize the scan).
    for (NodesType node = 0; node < layout_.nodeCount(); ++node) {
      supply = supplies_[node];
      if (supply > 0) {
        totalSupply += supply;
        supplyNodes.push_back(node);
      } else if (supply < 0) {
        demandNodes.push_back(node);
      }
    }
    if (totalSupply <= 0 || demandNodes.empty()) return true;

    timer.reset("part2");
    ArcVector candidateArcs;

    if (const auto* sparse = costProvider_.sparse()) {
      // Visit only stored routes, including in the single-demand case.
      const auto cols = layout_.numTargets();
      const auto invalid = layout_.invalidArc();
      std::vector<CostType> minima(cols,
                                   std::numeric_limits<CostType>::infinity());
      ArcVector winners(cols, invalid);
      for (const auto src : supplyNodes) {
        sparse->forEachInSlice(src, 0, cols, [&](size_t col, double cost) {
          if (cost < minima[col]) {
            minima[col] = cost;
            winners[col] = static_cast<ArcsType>(src) * cols + col;
          }
        });
      }
      for (const auto node : demandNodes) {
        const auto arc = winners[node - layout_.numSources()];
        if (arc != invalid) candidateArcs.push_back(arc);
      }
    } else if (supplyNodes.size() == 1 && demandNodes.size() == 1) {
      // Perform a reverse graph search from the sink to the source
      BoolVector reached(layout_.nodeCount(), false);
      NodesType srcNode = supplyNodes[0];
      NodesType tgtNode = demandNodes[0];
      std::vector<NodesType> stack;
      reached[tgtNode] = true;
      stack.push_back(tgtNode);
      while (!stack.empty()) {
        NodesType neighborSource;
        NodesType node = stack.back();
        stack.pop_back();
        if (node == srcNode) break;
        if (node < layout_.numSources()) continue;
        for (ArcsType arc = node - layout_.numSources();
             arc < layout_.realArcCount(); arc += layout_.numTargets()) {
          if (reached[neighborSource = layout_.endpoints(arc).sourceNode])
            continue;
          if (INF_FLOW >= totalSupply) {
            candidateArcs.push_back(arc);
            reached[neighborSource] = true;
            stack.push_back(neighborSource);
          }
        }
      }
    } else {
      // Find the min-cost incoming arc for each demand node (column minimum
      // of the cost matrix). Parallelized across supply rows using the
      // shared thread pool; each job owns a private slice of the accumulator
      // arrays to avoid any synchronization in the hot loop.
      const size_t numSupplyNodes = supplyNodes.size();
      const size_t numDemandNodes = demandNodes.size();
      const uint32_t numThreads = threadPool_.numThreads();
      const ArcsType invalidArc = layout_.invalidArc();

      // Per-job accumulators laid out contiguously:
      //   jobMinCosts[job * numDemandNodes .. (job+1)*numDemandNodes - 1]
      //   jobMinArcs [job * numDemandNodes .. (job+1)*numDemandNodes - 1]
      const size_t totalSlots =
          static_cast<size_t>(numThreads) * numDemandNodes;
      std::vector<CostType> jobMinCosts(totalSlots,
                                        std::numeric_limits<CostType>::max());
      std::vector<ArcsType> jobMinArcs(totalSlots, invalidArc);

      const auto firstDemand = demandNodes.front();
      const uint64_t firstTgtIdx = firstDemand - layout_.numSources();
      const size_t targetSpan = demandNodes.back() - firstDemand + 1;
      const bool contiguousTargets = targetSpan == numDemandNodes;
      const bool needsScratch = costProvider_.needsScratch();
      std::vector<CostType> rowBuffers(needsScratch ? numThreads * targetSpan
                                                    : 0);

      threadPool_.dispatch(numThreads, [&](uint64_t jobIdx) {
        const size_t firstSupplyIdx = (jobIdx * numSupplyNodes) / numThreads;
        const size_t endSupplyIdx =
            ((jobIdx + 1) * numSupplyNodes) / numThreads;
        CostType* FASTEST_OT_RESTRICT workerMinCosts =
            jobMinCosts.data() + jobIdx * numDemandNodes;
        ArcsType* FASTEST_OT_RESTRICT workerMinArcs =
            jobMinArcs.data() + jobIdx * numDemandNodes;
        CostType* FASTEST_OT_RESTRICT rowBuffer =
            needsScratch ? rowBuffers.data() + jobIdx * targetSpan : nullptr;
        for (size_t supplyIdx = firstSupplyIdx; supplyIdx < endSupplyIdx;
             ++supplyIdx) {
          const NodesType srcNode = supplyNodes[supplyIdx];
          const double* FASTEST_OT_RESTRICT rowCosts = costProvider_.blockCosts(
              srcNode, firstTgtIdx, targetSpan, rowBuffer);
          const ArcsType firstRowArc =
              static_cast<ArcsType>(srcNode) * layout_.numTargets() +
              firstTgtIdx;

          const auto updateMinima = [&](auto offsetForDemand) {
            for (size_t demandIdx = 0; demandIdx < numDemandNodes;
                 ++demandIdx) {
              const auto offset = offsetForDemand(demandIdx);
              if (rowCosts[offset] < workerMinCosts[demandIdx]) {
                workerMinCosts[demandIdx] = rowCosts[offset];
                workerMinArcs[demandIdx] = firstRowArc + offset;
              }
            }
          };
          if (contiguousTargets) {
            updateMinima([](size_t demandIdx) { return demandIdx; });
          } else {
            updateMinima([&](size_t demandIdx) {
              return demandNodes[demandIdx] - firstDemand;
            });
          }
        }
      });

      // Serial reduction: merge per-job results into global column minima.
      std::vector<CostType> minCosts(numDemandNodes,
                                     std::numeric_limits<CostType>::max());
      std::vector<ArcsType> minArcs(numDemandNodes, invalidArc);
      for (uint32_t jobIdx = 0; jobIdx < numThreads; ++jobIdx) {
        const CostType* workerMinCosts =
            jobMinCosts.data() + jobIdx * numDemandNodes;
        const ArcsType* workerMinArcs =
            jobMinArcs.data() + jobIdx * numDemandNodes;
        for (size_t demandIdx = 0; demandIdx < numDemandNodes; ++demandIdx) {
          if (workerMinCosts[demandIdx] < minCosts[demandIdx]) {
            minCosts[demandIdx] = workerMinCosts[demandIdx];
            minArcs[demandIdx] = workerMinArcs[demandIdx];
          }
        }
      }

      // Populate candidateArcs from the per-column winners.
      candidateArcs.reserve(candidateArcs.size() + numDemandNodes);
      for (size_t demandIdx = 0; demandIdx < numDemandNodes; ++demandIdx) {
        if (minArcs[demandIdx] != invalidArc) {
          candidateArcs.push_back(minArcs[demandIdx]);
        }
      }
    }

    // Apply candidates through the same pivot path used by run().
    for (ArcsType arc : candidateArcs) {
      lastArc = arc;
      const auto [srcNode, tgtNode] = _arcEndpoints(arc);
      if (arcIndex_.isTree(arc) ||
          _arcCost(arc) + potentials_[srcNode] - potentials_[tgtNode] >= 0)
        continue;
      if (!_performPivot(arc)) return false;
    }
    return true;
  }
};  // class NetworkSimplexSimple

}  // namespace fastest_ot
