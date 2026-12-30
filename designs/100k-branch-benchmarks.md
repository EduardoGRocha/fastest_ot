# FastestOT local branch benchmarks

Each run has 100,000 sources and 100,000 targets. Times are seconds. The
number in parentheses counts pivots after initialization. Each configuration
ran once. The parallel search can select different improving arcs on
successive runs, so pivot counts vary. Small differences need repeats.

| Configuration | Lazy equal | Lazy fractional | CSR equal | CSR fractional |
|---|---:|---:|---:|---:|
| main | 38.57 (3,521,394) | 170.76 (2,476,151) | — | — |
| CSR baseline | 40.86 (3,487,310) | 174.18 (2,484,250) | 6.03 (593,716) | 63.02 (684,527) |
| 4,096 control | 41.26 (3,475,621) | 155.78 (2,481,893) | 6.01 (579,468) | 52.15 (650,013) |
| Flexible ranges | 40.45 (3,536,328) | 141.47 (2,478,509) | 6.32 (616,105) | 48.70 (653,653) |
| Shift only | 39.55 (3,425,249) | 133.17 (2,481,809) | 6.28 (617,882) | 47.30 (661,701) |
| Early exit only | 37.38 (3,464,389) | 139.97 (2,484,630) | 5.25 (609,986) | 46.63 (648,787) |
| Both options | 37.83 (3,564,889) | 129.89 (2,481,365) | 5.02 (594,417) | 43.32 (649,618) |
| Pricing default | 39.37 (3,483,976) | 140.74 (2,480,565) | 5.92 (588,165) | 48.39 (655,363) |
| Pricing 16× | — | — | 6.56 (386,915) | 15.41 (378,282) |
| 16× and both options | — | — | 5.93 (377,881) | 14.80 (378,247) |

## Branch decisions

- Keep the flexible split for fractional workloads. Against the 4,096
  control, potential-update time falls on both fractional cases. The
  equal-weight CSR case has fewer than half a second of potential work.
- Expose both pivot options independently. The early exit includes a cache
  of the paths to the join. The smaller-side shift changes the order of
  floating-point additions.
- Keep the pricing multiplier configurable. On fractional CSR, the wider
  search at 16× cuts the number of main pivots and the time spent updating
  potentials. On equal weights the extra pricing time outweighs the savings.

All runs returned optimal status. Recomputed objectives agree within 1e-6
for each input across variants. The maximum absolute marginal error was
below 6e-12. The largest absolute reduced cost on a used route was below 1e-9.

## Branches

| Branch | Benchmark rows |
|---|---|
| `codex/sparse-transport` | CSR baseline |
| `codex/potential-ranges` | Flexible ranges |
| `codex/optional-pivots` | Shift only, early exit only, both options |
| `codex/sparse-pricing` | Pricing default, pricing 16×, 16× and both options |
| `codex/solver-notes` | Documentation on top of sparse pricing |

The notes and pricing branches have identical solver code. The 4,096 control and early prototype were temporary
profiling builds.

## How to compare the rows

- The CSR baseline adds sparse support to main. Main supports the two dense
  cases. The control halves the original range-size parameter to 4,096 and
  keeps exact splitting. The flexible version targets 4,096 ±25% near subtree
  boundaries. Both keep the 16,384-node dispatch threshold.
- Each pivot option uses flexible ranges. Early exit includes path caching for
  flow and tree updates. Smaller-side shifts include the artificial root when
  shifting the complement. Both settings default to off.
- Pricing default repeats the four cases on the pricing branch. The parallel
  CSR multiplier defaults to 4. The 16× rows use the same binary. A multiplier
  applies only to sparse inputs.
- The additional early prototype in the [full phase data](phases.csv) ran on
  the original range splitter before the switches were added.

## Timings by phase

Solve time starts after construction and includes the optimality check.
The CSV also includes setup, combined wall time, process CPU time, the
initialization phases, main-loop phases, pivot counts, objective, marginal
error and maximum absolute reduced cost on routes with flow. Times ending
in `_s` are seconds. The cost timer sums work across threads inside pricing
and initialization. The initialization timer includes the warm-start pivots.
These nested times overlap the wall clock.

### Lazy Euclidean with equal weights

| Configuration | Setup | Solve | Pricing | Join | Leave | Flow and membership | Tree | Potentials |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| main | 0.644 | 38.570 | 24.581 | 4.486 | 2.377 | 0.194 | 1.738 | 4.650 |
| CSR baseline | 0.630 | 40.859 | 27.361 | 4.155 | 2.250 | 0.186 | 1.684 | 4.663 |
| 4,096 control | 0.660 | 41.259 | 27.718 | 4.296 | 2.251 | 0.196 | 1.674 | 4.577 |
| Flexible ranges | 0.646 | 40.448 | 27.318 | 4.352 | 2.250 | 0.194 | 1.683 | 4.092 |
| Shift only | 0.642 | 39.545 | 27.171 | 4.226 | 2.169 | 0.199 | 1.662 | 3.565 |
| Early exit only | 0.646 | 37.380 | 26.860 | 4.437 | 0.912 | 0.183 | 0.491 | 3.945 |
| Both options | 0.632 | 37.831 | 27.586 | 4.588 | 0.885 | 0.181 | 0.492 | 3.531 |
| Pricing default | 0.647 | 39.369 | 26.699 | 4.152 | 2.126 | 0.191 | 1.647 | 3.968 |

### Lazy Euclidean with fractional weights

| Configuration | Setup | Solve | Pricing | Join | Leave | Flow and membership | Tree | Potentials |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| main | 0.640 | 170.757 | 27.511 | 6.141 | 3.894 | 6.789 | 5.671 | 120.296 |
| CSR baseline | 0.655 | 174.176 | 29.500 | 6.175 | 3.918 | 7.322 | 5.724 | 121.064 |
| 4,096 control | 0.698 | 155.780 | 25.577 | 5.820 | 3.731 | 6.989 | 5.648 | 107.560 |
| Flexible ranges | 0.654 | 141.473 | 23.906 | 5.933 | 3.745 | 6.885 | 5.718 | 94.836 |
| Shift only | 0.641 | 133.166 | 24.856 | 5.886 | 3.669 | 7.011 | 5.678 | 86.106 |
| Early exit only | 0.623 | 139.972 | 24.933 | 6.066 | 3.107 | 6.632 | 4.399 | 94.379 |
| Both options | 0.638 | 129.888 | 24.983 | 6.006 | 3.041 | 6.471 | 4.366 | 84.566 |
| Pricing default | 0.639 | 140.739 | 24.616 | 5.818 | 3.608 | 6.877 | 5.657 | 93.697 |

### CSR with equal weights

| Configuration | Setup | Solve | Pricing | Join | Leave | Flow and membership | Tree | Potentials |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CSR baseline | 0.081 | 6.026 | 2.534 | 1.250 | 0.869 | 0.190 | 0.678 | 0.410 |
| 4,096 control | 0.082 | 6.005 | 2.459 | 1.265 | 0.894 | 0.184 | 0.704 | 0.406 |
| Flexible ranges | 0.081 | 6.321 | 2.587 | 1.354 | 0.942 | 0.195 | 0.739 | 0.405 |
| Shift only | 0.079 | 6.277 | 2.581 | 1.347 | 0.917 | 0.199 | 0.736 | 0.395 |
| Early exit only | 0.081 | 5.247 | 2.589 | 1.378 | 0.342 | 0.195 | 0.238 | 0.404 |
| Both options | 0.093 | 5.021 | 2.467 | 1.334 | 0.328 | 0.187 | 0.227 | 0.381 |
| Pricing default | 0.078 | 5.925 | 2.453 | 1.258 | 0.858 | 0.189 | 0.693 | 0.377 |
| Pricing 16× | 0.079 | 6.558 | 4.083 | 0.993 | 0.496 | 0.132 | 0.379 | 0.409 |
| 16× and both options | 0.080 | 5.932 | 3.997 | 0.991 | 0.212 | 0.129 | 0.148 | 0.392 |

### CSR with fractional weights

| Configuration | Setup | Solve | Pricing | Join | Leave | Flow and membership | Tree | Potentials |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CSR baseline | 0.080 | 63.024 | 4.235 | 4.173 | 2.602 | 4.545 | 4.046 | 43.290 |
| 4,096 control | 0.083 | 52.151 | 3.584 | 3.522 | 2.348 | 4.112 | 3.714 | 34.748 |
| Flexible ranges | 0.080 | 48.701 | 3.680 | 3.687 | 2.459 | 4.249 | 3.913 | 30.587 |
| Shift only | 0.080 | 47.302 | 3.700 | 3.710 | 2.495 | 4.422 | 3.965 | 28.882 |
| Early exit only | 0.079 | 46.629 | 3.640 | 3.767 | 1.886 | 4.010 | 2.855 | 30.343 |
| Both options | 0.077 | 43.315 | 3.468 | 3.694 | 1.845 | 3.923 | 2.819 | 27.439 |
| Pricing default | 0.078 | 48.388 | 3.558 | 3.688 | 2.429 | 4.305 | 3.939 | 30.338 |
| Pricing 16× | 0.078 | 15.408 | 4.495 | 1.022 | 0.579 | 1.164 | 0.736 | 7.342 |
| 16× and both options | 0.079 | 14.803 | 4.453 | 1.037 | 0.494 | 1.106 | 0.548 | 7.095 |

## Inputs and checks

The profiling build used GCC, C++20, Release optimization and the default
16-worker pool on an AMD Ryzen 7 9800X3D 8-Core Processor.
A timing-only dump after the initial
pivots separates initialization from the main loop. Each solve resumed in
batches of 100,000 pivots. Setup starts after cost-kernel construction.
The harness checks optimal status, nonnegative flows, both marginals, and
the objective recomputed from occupied routes. The two cost models use
different cost data and share the same weights.

Dense lazy uses the 2D 100K fixture with Euclidean distance. CSR uses
`benchmarks/sparse.py` with `instance(100000, 200, False, make_dense=False)`.
Each row has 200 stored routes including the diagonal, for 20 million total
and 0.2% density. For equal weights both marginals are all ones. For fractional
weights the benchmark draws two consecutive sets of 100,000 uniform weights
from NumPy’s `default_rng(312)` on [0.25, 1.75), then rescales the second
set to the total of the first. The solver receives negated target weights.
