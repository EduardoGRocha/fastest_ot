`pip install fastest-ot`

# Fastest OT

A humble attempt to be the fastest exact optimal transport solver available.

Maintainer: [Eduardo Rocha](https://www.linkedin.com/in/egrocha/).
See [DESIGN.md](./DESIGN.md) for a detailed walkthrough the design decisions.

## Why?

This repo is another reimplementation of a network simplex algorithm. So the question is why? To answer that, it is important to understand the state of its reference open source.

As far as I am aware, the current reference implementation for the network simplex algorithm is the version implemented in the LEMON graph library as part of [Péter Kovács's Ph.D. project](https://egres.elte.hu/tr/egres-13-04_September_2013.pdf). Unfortunately, the library seems to not be receiving updates recently (in fact, [the project's website](https://lemon.cs.elte.hu/) is dead, but luckily there is a mirror on [Github](https://github.com/The-OpenROAD-Project/lemon-graph)).

While there are good alternatives for most open source graph algorithms, there doesn't seem to be other available alternatives for exact EMD computation. On the other hand, there is demand for this algorithm and many implementations deal with that by manually copying the original code and adding their modification (e.g. [Nicolas Bonneel's reimplementation of the algorithm](https://github.com/nbonneel/network_simplex)).
As far as I am aware, the current best (i.e. fastest and most feature-rich) implementation is available as part of the [Python Optimal Transport (POT) library](https://github.com/PythonOT/POT).

However, that piece of code has never been fully maintained. Instead, only local modifications are added without
major modifications. This approach has reached its limitation. With every addition, the code became more
entangled and difficult to reason about its correctness. Furthermore, by attempting to be overly generic, 
significant optimizations are blocked.

Scanning through the code, I identified the following flaws in the current POT implementation (most carried over from other codebases): 

- Outdated C++ standard, missing on features that would improve maintainability
- Lack of abstractions for complex internal data structure such as the spanning tree
- Suboptimal memory access pattern and memory allocation
- Limited SIMD and multi-thread support
- Lack of C++ tests and benchmarks (one needs to use the Python bindings to run them)

Gökçehan Kara’s [parallel network simplex solver](https://github.com/gokcehan/pns)
already uses block pricing, OpenMP reductions and SIMD scans for general
minimum-cost flow. Its [parallel AVX2 loop](https://github.com/gokcehan/pns/blob/main/pns.cpp#L314-L322)
gathers the two endpoint potentials for each arc. For dense transport, FastestOT
can hold one source potential constant and read consecutive target potentials.
A persistent pool shares the search and stops assigning blocks once a worker
finds an improving arc. CSR pricing still gathers target potentials for the
stored routes.

## What?

FastestOT solves balanced, uncapacitated transport with a dense matrix, a lazy
cost kernel, or sparse costs on a fixed set of allowed routes. All three use
the same simplex pivots and store only nonzero flows. Lazy and sparse inputs
avoid allocating an entire cost matrix.

## Current Benchmark Numbers

Both lazy solvers ran on the same 40K × 40K instance with 2D squared-Euclidean
costs on an AMD Ryzen 7 9800X3D running Linux. Their optimal costs agreed to
floating-point precision.

| Solver | Threads | Solve time |
| --- | ---: | ---: |
| fastestOT | 1 | 20.298 s |
| fastestOT | 16 | 6.318 s |
| [POT `emd2_lazy` (PR #813)](https://github.com/PythonOT/POT/pull/813) | 1 | 266.885 s |

fastestOT was **13.1× faster at the same thread count**. Its times are the
medians of three runs and include C++ solver initialization. The POT time is
for one call to `emd2_lazy`.

The older POT reference solver stores each arc state as a signed byte.
The [POT lazy solver benchmarked here](https://github.com/PythonOT/POT/blob/a35dba75478c647c65ae216c2b1b72f2bd1fc6a7/ot/lp/EMD_wrapper.cpp#L603-L607)
packs each state into two bits, which still takes about **400 MB** for 1.6
billion real arcs. fastestOT stores basis membership sparsely, so it avoids
allocating state for every arc.

## Design Philosophy

As a design philosophy, we want to offer the best performance without limiting what the user can do. At the same time, we want to keep the set of responsibilities for the sovler small. This means:

- We skip the copy of the flow matrix
  - In the eager case, we pass a pointer as cost matrix. This pointer is not modified, but the user must ensure that the pointer is valid throughout the code's lifecycle
- We do not compact the flow matrix (to remove 0 capacity supply/demand nodes)
  - The user has to explicitly compact the matrix, if desired
- We do not rely on general abstractions. Instead, each solver has its own implementation
- We do not offer arcMixing. The user needs to perform the mixing outside the solver, if desired

## License

fastestOT's solver is a full rewrite of POT's solver. The rewrite would probably grant its own license terms, but decided to keep [MIT License](LICENSE.md).

The vendored POT code includes the [POT license](include/pot/LICENSE). The LEMON
license is included alongside the LEMON-derived code in
[POT](include/pot/LICENSE.LEMON) and
[Bonneel’s reference solver](include/bonneel_ot/LICENSE.LEMON).


## TODO

If you would like to contribute, here is the set of features up for consideration

- [ ] Verify builds and tests on macOS, Windows, and Arm
- [ ] Provide a utility function to perform arc mixing
- [ ] Provide functionality to compact the cost matrix to remove nodes with zero supply/demand
- [ ] Provide functionality for warm start
- [x] Support sparse cost matrices
- [ ] Add progress callbacks and a `verify_solution()` helper
- [ ] Evaluate adaptive pricing, candidate lists, Devex, steepest edge and cycle-length scoring
- [ ] Explore route capacities, lower bounds and general flow networks
- [ ] Implement integer/float costs and flows
- [ ] Add the Leq/Geq solvers for unbalanced problems (these were also broken in the original implementation)

---

## Getting Started

### C++ Usage

A source build needs a C++20 compiler, CMake 3.28.3 or newer, and Python 3.10 or newer with development headers. Install NumPy to run the Python examples and tests.

Clone the [fastestOT repository](https://github.com/EduardoGRocha/fastest_ot) and build it with CMake.
```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
cmake --build build --target generate_test_data
ctest --test-dir build --output-on-failure
```

See [the dense solver architecture](designs/solver-architecture.md) for component
responsibilities and input contracts.

The C++ API is in `include/fastest_ot/solver_runner.h`; CMake builds the
`fastestOT_test` executable and `_fastest_ot` Python extension. Test
fixtures are generated locally under the ignored `data/` directory. Run
`generate_test_data` after a fresh clone or when adding test cases. The target
reuses existing fixtures and computes any missing references. The default suite
includes solver instances through 10K × 10K. To generate and run the larger
instances, configure with `-DFASTEST_OT_ENABLE_LARGE_TESTS=ON` and rerun the
generation target. On hosts with many cores, set `OMP_NUM_THREADS` to a small
value when running the Bonneel reference tests to avoid oversubscription.

After building, run the Python binding checks with:

```sh
PYTHONPATH="$PWD/build:$PWD/src" python3 tests/python_bindings_test.py
```

### Platform support

Linux x86-64 has been tested. The code was developed with portability in mind,
including runtime SIMD selection and platform-specific build paths. macOS,
Windows, and Arm are best-effort targets and have yet to be tested.

### SIMD build modes

C++ consumers should link the CMake target `ot_core` to include the SIMD kernels.
The default build uses Highway runtime dispatch for built-in cost kernels and
reduced-cost scans. Highway selects a SIMD target supported by the CPU.
For a build tuned to the current machine, use one of the following commands.

```sh
cmake -S . -B build-native -DCMAKE_BUILD_TYPE=Release -DFASTEST_OT_NATIVE_TUNING=ON
python -m pip install . -Ccmake.define.FASTEST_OT_NATIVE_TUNING=ON
```

Native mode uses compile-time SIMD selection. GCC and Clang use host tuning
where supported. MSVC on x64 uses AVX2, which requires an AVX2-capable host.
Use the default build for binaries intended to run on other CPUs.

### Python Bindings

The project now includes Python bindings via nanobind, allowing you to use the high-performance solver from Python with NumPy arrays.

#### Installation

```bash
# Build and install in editable mode (development)
pip install -e .

# Or install from source
pip install .
```

#### Quick Start

```python
import numpy as np
from fastest_ot import DenseNetworkSimplex

# Create a simple optimal transport problem
n1, n2 = 3, 3
sources = np.array([1.0, 1.0, 1.0])  # Supply at each source
targets = np.array([-1.0, -1.0, -1.0])  # Demand at each target (negative)
costs = np.random.rand(n1, n2)  # Transport costs

# Create and run solver
solver = DenseNetworkSimplex(sources, targets, costs)
status = solver.run()

# Extract results
rows, cols, values, shape = solver.flow_matrix()
flows = np.zeros(shape)
flows[rows, cols] = values
objective = solver.objective_value()
potentials = np.array(solver.potentials())

print(f"Status: {status}")
print(f"Optimal cost: {objective}")
print(f"Flow matrix:\n{flows}")
```

#### Lazy solve with Euclidean costs

Build a reusable cost kernel from point coordinates and pass it to
`DenseNetworkSimplex`. This 2D example transports one unit of mass from each
of three sources to three targets: `(0, 0)` to `(3, 4)` (cost `5`),
`(10, 0)` to `(10, 2)` (cost `2`), and `(20, 0)` to `(20, 3)` (cost `3`).

```python
import numpy as np
from fastest_ot import DenseNetworkSimplex, build_cost_kernel

kernel = build_cost_kernel(
    source_coords=np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]]),
    target_coords=np.array([[3.0, 4.0], [10.0, 2.0], [20.0, 3.0]]),
    metric="euclidean",
)
solver = DenseNetworkSimplex(
    sources=np.array([1.0, 1.0, 1.0]),
    targets=np.array([-1.0, -1.0, -1.0]),
    kernel=kernel,
)
solver.run()
print(solver.objective_value())  # 10.0
```

The supported metrics are `"euclidean"` (the default), `"squared_euclidean"`,
and `"l1"`.

#### Custom native cost functions

`NativeCostKernel` accepts batched row-slice callbacks compiled with C/C++,
Cython, or Numba. Costs are evaluated lazily without a Python callback or a full
cost matrix. Supply a finite, nonnegative upper bound to avoid scanning all
arc costs during initialization.

See [the native cost API](docs/native_costs.md) and the runnable
[raw/normalized Levenshtein examples](examples/native_costs/README.md#levenshtein). Optimized
[external Euclidean examples](examples/native_costs/README.md#euclidean) demonstrate C/C++,
Cython, and Numba callbacks. See [the design and measured findings](designs/native-cost-kernels.md).

#### API Reference

**`DenseNetworkSimplex(sources, targets, costs)`**

Create a solver instance. The lengths of `sources` and `targets` determine the problem dimensions `n1` and `n2`.

- `sources` is a one-dimensional NumPy array of nonnegative supplies.
- `targets` is a one-dimensional NumPy array of nonpositive demands.
- `costs` is a C-contiguous NumPy matrix of shape `(len(sources), len(targets))`.

**`DenseNetworkSimplex(sources, targets, kernel)`**

Create a solver using a kernel from `build_cost_kernel()`, `build_sparse_cost_kernel()` or
`NativeCostKernel`. For coordinate kernels, `len(sources)` and `len(targets)`
must match the kernel's source and target counts.

**`build_sparse_cost_kernel(costs)`**

Pass a two-dimensional SciPy CSR or COO matrix or array. Only stored routes
are allowed. An explicitly stored zero is a free route. Converting a dense
array to CSR can drop these zeros. Supply each route once, with a finite,
nonnegative cost. The kernel copies the data and can be reused.

```python
import numpy as np
from scipy.sparse import coo_array
from fastest_ot import DenseNetworkSimplex, ProblemType, build_sparse_cost_kernel

costs = coo_array(([0., 3., 1.], ([0, 0, 1], [0, 1, 1])), shape=(2, 2))
kernel = build_sparse_cost_kernel(costs)
solver = DenseNetworkSimplex(np.array([.6, .4]), np.array([-.5, -.5]), kernel)
if solver.run() == ProblemType.OPTIMAL.value:
    print(solver.objective_value())  # 0.7
```

Even balanced weights can give `ProblemType.INFEASIBLE.value` if the allowed
routes cannot carry the required mass. The solver stores costs in CSR, skips
empty rows, and packs target potentials in CSR order for the dense SIMD scan.
Arc IDs and index limits are the same as in the dense solver.

### Solver settings

The two experimental pivot options are independent and disabled by default.
Pass these keyword arguments to the solver constructor. C++ callers can
supply the corresponding `SolverOptions` as the final constructor argument.

| Python keyword | C++ field | Default | Effect |
|---|---|---|---|
| `early_exit_zero_flow` | `earlyExitZeroFlow` | `False` | Cache the two cycle paths. Stop the leaving-arc search at the first zero in tie order. |
| `shift_smaller_side` | `shiftSmallerSide` | `False` | Apply an opposite shift to the smaller complement when the shift is within the cost guard. Rounding can affect convergence. |
| `sparse_pricing_multiplier` | `sparsePricingMultiplier` | `None` | Positive integer for CSR pricing. Larger values search more routes before accepting an improving arc. |

For CSR the combined pricing target is the multiplier times
`max(10, floor(sqrt(nnz)))`. The default multiplier is 4 with multiple workers
and 1 with a single worker. Workers finish whole rows, so the count can vary.
If no candidate qualifies, the search continues until it checks all routes.
For example, pass `sparse_pricing_multiplier=16` to try a wider search.

See the [network simplex roadmap](designs/network-simplex-ideas.md) for
planned experiments and the [pivot rules](designs/solver-architecture.md#zero-flow-pivots)
for the leaving-arc tie order.

**`build_cost_kernel(source_coords, target_coords, metric="euclidean")`**

Build a reusable point-cloud cost kernel from finite coordinate arrays of shape
`(n1, d)` and `(n2, d)` for the same positive dimension count `d`. Supported
metrics are `"euclidean"`, `"squared_euclidean"`, and `"l1"`. Coordinates are
copied into the kernel's internal layout.

**Methods:**

- `run(max_iters=0)` → int: Run the solver. Returns a `ProblemType` status.
- `status()` → int: Get the current solver status.
- `flow(src, tgt)` → float: Get flow from source `src` to target `tgt` (both zero-based).
- `flow_matrix()` → tuple of `(rows, cols, values, shape)`. The first three entries are one-dimensional NumPy arrays containing the zero-based source indices, target indices, and values of nonzero flows. `shape` is `(n1, n2)`. Allocate a dense array only if you need one.
- `objective_value()` → float: Get the optimal transport cost.
- `potentials()` → list: Get `n1 + n2` node potentials in source-then-target order.
- `n1()`, `n2()`: Get problem dimensions.

**`ProblemType` enum:**

- `ProblemType.OPTIMAL` - Solver converged to optimal solution
- `ProblemType.INFEASIBLE` - Problem has no feasible solution
- `ProblemType.UNBOUNDED` - Problem is unbounded
- `ProblemType.MAX_ITER_REACHED` - Iteration limit reached (ready to run)

#### Notes

- **Supply/Demand Balance**: Only balanced problems are supported. Total supply must equal total demand. With negative target demands, `sources.sum() + targets.sum()` must be zero.
- **Array Format**: Input arrays must be C-contiguous and use float64 (NumPy's default).
- **Input lifetime**: Keep the weight arrays and any eager cost matrix unchanged while using the solver. `build_cost_kernel()` copies the point arrays, so the resulting kernel can be reused independently of the original coordinate buffers.

## Selecting large C++ tests

Default CTest discovery includes instances smaller than 20K × 40K. The
following commands register the larger cases and run the 100K × 100K case
when its saved inputs and reference objective are available.

```sh
cmake -S . -B build -DFASTEST_OT_ENABLE_LARGE_TESTS=ON
cmake --build build --target fastestOT_test
ctest --test-dir build -R 'LargeTests/.*100000x100000' --output-on-failure
```

## Style

We follow Google's C++ style guide, but deviate in a few ways where reasonable

- We use #pragma once in headers
- Classes should not have public fields. Use structs for that
