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
- `CostKernel::blockCosts()` returns a contiguous block of stored costs.
  Dense matrices and CSR rows lend their storage. Lazy kernels fill the
  caller's scratch buffer with `computeRowSlice()`. CSR blocks carry target
  columns alongside costs. The tree index stores row-local positions so
  pricing can mask basic arcs directly in either layout.
- `ParallelEnteringArcSearch` describes row-bounded blocks, prepares costs,
  builds current membership masks, performs SIMD scans and reduces candidates.
  Raw cost preparation depends on the cost inputs alone. Scanning requires
  stable potentials and basis membership. Workers reuse their result storage.

Pricing uses one SIMD scan loop for dense, lazy and CSR costs. Each block
covers part or all of one source row. Workers finish a batch of blocks before
checking the arc budget, so a long CSR row can be shared across workers.
Dense pricing checks for an improving arc after every block. The next search
starts at the first unvisited block, wrapping at the end of the scan. The
persistent worker pool also runs potential updates.

## Input and ownership contracts

The solver accepts finite, nonnegative source weights and finite, nonpositive
target weights. The sums of supply and demand must agree. For unbalanced inputs,
the error reports both totals.

Sized wrappers check matrix and coordinate lengths, iteration budgets, and
dimension arithmetic. Raw-pointer callers provide the required buffer lengths
and keep the buffers alive. Supply either a dense cost matrix or a cost kernel.

## Tests

Component tests cover tree invariants after edge exchanges, cost storage and
row slices, pricing bounds and candidate reuse, and dense index limits. Small
solver tests verify assignments, reduced costs, resumed runs, zero weights,
and input diagnostics.
