# Native cost callbacks and Euclidean kernels

## Implementation

Native callbacks compute a contiguous slice within one source row into a supplied
buffer. The C ABI uses 64-bit row/column/count arguments and an opaque context.
Calls bypass Python and may run concurrently, so code and context must remain
alive, outputs must be independent, and callbacks must not use the Python API.
The Python adapters retain data/code owners and release the GIL during solving.
Finite, nonnegative costs require a finite, nonnegative upper bound. See
[the API contract](../docs/native_costs.md) for lifetimes and restrictions.

The generic native Euclidean path keeps eight SIMD accumulators in registers
across dimensions and writes final square-rooted distances once. Smaller vector
groups and scalar tails cover partial blocks. Specialized 1D/2D/3D paths remain.
The external examples share a padded structure-of-arrays encoding; Numba also
provides cached fixed-dimension callbacks. No high-dimensional dispatch table or
collection of tuning variants is part of the solver.

## Recorded findings

These are historical measurements from October 18, 2026 on a Ryzen 7 9800X3D,
GCC 14.3.0 with native SIMD flags, not new measurements of the cleaned PR.
The original implementations are identifiable as 744ddc4 (callback API),
4b004ac (external kernels), 3d3bd3f (initialization/Numba), and dcc023e (native
register blocking). The development branches preserve the full experiment history.
Raw result dumps and one-off campaign scripts are excluded from the merge stack.

For the final 10D register-blocking comparison, seven shuffled-order repetitions
used the same generated points, 100 ms fixed-work cost samples and a 1K x 5K OT
instance. Preparation, JIT compilation and objective extraction were excluded.
Cost samples used one pinned core; solves restored the original CPU affinity.

| Measurement | Previous native | Retained native |
| --- | ---: | ---: |
| 128-arc slices | 0.8404 ns/arc | 0.4622 ns/arc |
| 8,192-arc slices | 0.7600 ns/arc | 0.6108 ns/arc |
| Core OT solve | 235.84 ms | 226.45 ms |

This supports retaining the compact optimization for these workloads. Very short
high-dimensional slices can lose performance. Earlier 2D comparisons did not show
a consistent full-solve advantage for external callbacks; fully unrolled Numba
won some cost-throughput comparisons without consistently winning whole solves.
Kernel throughput must therefore be interpreted separately from solver time.

The timing bridge used -O3, while the production nanobind extension had its own
-Os flags. These figures are core measurements, not installed-package timings.
They do not establish performance on ARM, Windows, other inputs or all dimensions.
The cleanup does not change production compiler flags or add a new benchmark suite.

Fixed-dimension specialization can also benefit existing built-in kernels. A
JIT or precompiled specialization can unroll the dimension loop so the compiler
sees the live coordinates and partial sums together. That can keep more
accumulators in registers and reduce loads and stores in a generic loop.

## Regression coverage

Optional test helpers cover native/C/C++/Cython/Numba slices, scalar costs, row
bounds, SIMD tails, offsets, misaligned outputs, and independent NumPy references
through 128 dimensions. Small transport solves compare lazy costs with a dense
matrix. Callback integration checks cover lifetime retention, GIL release,
concurrent use, non-unit costs, byte sequences and empty inputs. The test bridge is not installed and retains no
historical kernel implementation or timing API.
