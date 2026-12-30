# Dense solver architecture

The dense solver is specialized for balanced, uncapacitated transport on a
complete bipartite graph. The C++ API provides solver construction, execution,
and result access.

## Responsibilities

- `DenseNetworkSimplex` owns initialization, flow augmentation, basis membership,
  potentials and status. Warm start and normal iterations use the same pivot
  procedure, with a local plan containing the entering edge, leaving child and
  attachment endpoints.
- `BasisTree` encapsulates the packed parent/subtree arrays, DFS thread links and
  edge orientation. It initializes the artificial star, locates joins, traverses
  subtrees and exchanges edges. Exchange scratch is local. The tree derives
  parent-edge IDs from endpoints.
- `TreeArcIndex` tracks tree membership using small per-source inline storage
  with vector spill. A basis arc can carry zero flow.
- `DenseBipartiteLayout` checks index widths and encodes row-major real arcs.
  The C++ graph template supplies the source and target dimensions.
- `CostProvider` holds one borrowed dense matrix or shared kernel with matching
  dimensions. A block is identified by its source row, starting target column,
  and length. Matrix slices return a direct pointer. Lazy slices fill a buffer
  supplied by the caller.
- `ParallelEnteringArcSearch` describes row-bounded blocks, prepares costs,
  builds current membership masks, performs SIMD scans and reduces candidates.
  Raw cost preparation depends on the cost inputs alone. Scanning requires
  stable potentials and basis membership. Workers reuse their result storage.

Pricing uses SIMD reduced-cost scans over row-bounded blocks. The scan cursor
carries forward between searches, and a persistent worker pool runs pricing
and potential updates.

## Zero-flow pivots

The early exit and smaller-side shift are experimental. Enable either option
independently when constructing the solver.

A zero step skips cycle augmentation. The basis still changes, so exchange the
tree edges, update membership and shift potentials as usual.

With `early_exit_zero_flow=True`, save the two parent paths while finding
the join. Check eligible arcs from the join down
to the target and then from the source up to the join. Keep the first minimum
in this order. This preserves the former tie rule and lets the scan stop at
an exact zero because the transport model has zero lower bounds. Reuse the
paths for flow changes and subtree-size repair before the next pivot.

See [Cunningham’s leaving rule in Trick’s notes, p. 52](https://fac-mtrick02.tepper.cmu.edu/blog/wp-content/uploads/2010/11/notes.pdf#page=52)
for the ordering. The early stop uses the flow lower bound.

## Shifting the smaller side

By default the detached subtree receives the potential change. Setting
`shift_smaller_side=True` allows the complement, including the artificial
root, to receive the opposite change when it contains fewer nodes. Both
choices give the same potential differences in exact arithmetic. The solver
keeps the original direction for shifts larger than the maximum cost bound
plus one to limit cancellation during artificial pivots. Rounding can still
change the pivot sequence. Both options default to false and are independent.
C++ callers pass `SolverOptions` as the final constructor argument.

## Input and ownership contracts

The solver accepts finite, nonnegative source weights and finite, nonpositive
target weights. The sums of supply and demand must agree. For unbalanced inputs,
the error reports both totals.

Sized wrappers check matrix and coordinate lengths, iteration budgets, and
dimension arithmetic. Raw-pointer callers provide the required buffer lengths
and keep the buffers alive.

CSR kernels own their row offsets, sorted column indices and costs. Missing
arcs are forbidden and stored zeros remain eligible. A CSR row is a pricing
block. Its immutable costs are contiguous. Workers gather the current target
potentials and mask tree arcs by their offsets in that row. Dense solvers
retain direct row-major indexing.

## Tests

Component tests cover tree invariants after edge exchanges, cost storage and
row slices, pricing bounds and candidate reuse, and dense index limits. Small
solver tests verify assignments, reduced costs, resumed runs, zero weights,
and input diagnostics.
