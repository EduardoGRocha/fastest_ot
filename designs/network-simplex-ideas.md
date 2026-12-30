# Network simplex ideas

These are open questions inspired by [Jeffrey Horn’s network flow solver](https://github.com/jeffreyhorn/network_flow_solver).
The [design history](../DESIGN.md#ideas-that-were-tried-and-rejected) records
earlier experiments with Devex and lists of entering arcs.

## Can we choose better pivots without maintaining weights for every arc?

Keep the best few improving arcs from one SIMD search. Before changing the
tree, find the common ancestor for each candidate and count the tree edges
on the two paths to it. For a path of length `k` and reduced cost `r`, maximize
`r² / (k + 1)` among eligible arcs. Each unit of flow changes all `k + 1` cycle
arcs by one in magnitude, so this gives the exact steepest-edge score within
the shortlist. Horn’s [Devex scan](https://github.com/jeffreyhorn/network_flow_solver/blob/main/src/network_solver/simplex_pricing.py#L310-L356) uses stored weights.

FastestOT already walks these paths in [leaving-arc selection](../include/fastest_ot/dense_network_simplex.h#L548).
Counting only the winner comes too late to change the choice. Keep the winning
pivot plan to avoid walking its paths again, and discard the other candidates
after each pivot. This avoids reusing stale candidates across tree changes.

The cycle length tells us how many flows may change. The cut determines how
many potentials we shift, and a zero-flow pivot can still have a large cut.
Compare total time, main pivots, zero-flow pivots, nodes shifted, and pricing
overhead against ordinary reduced-cost pricing at the same search budget.
Use both unit and unequal weights. Verify the objective and marginal errors.

## Features worth exploring

| Idea | First question for FastestOT |
|---|---|
| [Warm starts](https://github.com/jeffreyhorn/network_flow_solver/blob/main/src/network_solver/solver.py#L13-L49) | Can we export and restore a spanning tree, including zero-flow basic arcs? Start with changed costs on the same routes and weights. Recompute potentials. Changed weights require a feasibility check and possibly a repair. |
| [Capacities and lower bounds](https://github.com/jeffreyhorn/network_flow_solver/blob/main/src/network_solver/data.py#L41-L86) | Can a separate bounded solver track nonbasic arcs at either bound? Pricing must check both residual directions. A route can hit its opposite bound without exchanging tree edges. |
| [General network topologies](https://github.com/jeffreyhorn/network_flow_solver/blob/main/src/network_solver/data.py#L92-L176) | Can we reuse the tree with explicit arc IDs, arbitrary endpoints, parallel arcs and intermediate nodes with zero net supply? Keep direct row-major indexing in the bipartite solver. |
| [Candidate lists and Devex](https://github.com/jeffreyhorn/network_flow_solver/blob/main/src/network_solver/simplex_pricing.py#L144-L209) | Can we cheaply recheck a small list against current potentials and tree membership, with a complete scan before declaring optimality? Measure the extra memory traffic separately for sparse, eager and lazy inputs. |
| [Adaptive search](https://github.com/jeffreyhorn/network_flow_solver/blob/main/src/network_solver/simplex_adaptive.py#L98-L150) | Horn uses the fraction of degenerate pivots. Compare that signal with time spent searching and updating the tree, keeping the fixed 16× sparse baseline. Track the search budget over the whole solve. |
| [Progress callbacks](https://github.com/jeffreyhorn/network_flow_solver/blob/main/src/network_solver/simplex.py#L1142-L1154) and [diagnostics](https://github.com/jeffreyhorn/network_flow_solver/blob/main/src/network_solver/diagnostics.py) | Can we expose periodic pivot counts, objective, time per phase and degeneracy with negligible cost when disabled? A callback lets Python handle progress bars. |
| Solution verification | Add `verify_solution()` to check nonnegative flows, both marginals, allowed routes, dual feasibility and complementary slackness. Report the largest violation and its location. Stream lazy inputs in blocks. |

## Adaptive pricing experiment

Start with the configured sparse multiplier. Time pricing and tree work in
windows of pivots. If smoothed tree time exceeds twice the pricing time,
try doubling the budget. Bound the search by the number of stored arcs
and set a minimum sample size and a cooldown. Record the pivot number,
multiplier, cumulative phase times and decision history. Compare the full
solve against fixed multipliers, including 4× and 16×, across several seeds.
Pivot costs and objective changes vary over a solve, so successive windows
alone cannot establish whether a change helped.

## Benchmarks

Keep the floating-point POT comparison. Add an integer transportation case
for [OR-Tools](https://github.com/google/or-tools/blob/stable/ortools/graph/min_cost_flow.h)
using identical balanced supplies and costs for all solvers. Check mass balance
and recompute the objective from the returned flows. Report setup and solve
time separately. Screen [NETGEN, GRIDGEN and GOTO](https://github.com/jeffreyhorn/network_flow_solver/blob/main/benchmarks/scripts/download_dimacs.py#L53-L160)
for capacities and transshipment before comparing them with bipartite OT.
