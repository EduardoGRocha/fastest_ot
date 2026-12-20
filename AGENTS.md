# AGENTS.md

## Project Overview

fastestOT is a C++20 network simplex solver for balanced, uncapacitated optimal transport on complete bipartite graphs. It supports eager pricing from a dense cost matrix and lazy pricing from a built-in or custom cost kernel. Sparse problem support is planned.

### Code Layout

- The C++ API is in [`solver_runner.h`](include/fastest_ot/solver_runner.h). The solver uses `BasisTree` for the spanning tree, `TreeArcIndex` for basis membership, and `ParallelEnteringArcSearch` for pricing. See the [solver architecture](designs/solver-architecture.md) for component boundaries and ownership rules.
- `CostProvider` serves matrix or kernel-backed costs. `src/simd_kernels.cc` dispatches built-in point-cloud costs and reduced-cost scans through Highway.
- The Python package lives in `src/fastest_ot/`. The nanobind extension is implemented in `src/python_bindings.cpp`. Python inputs use nonnegative supplies and nonpositive demands. `flow_matrix()` returns NumPy arrays of nonzero flows and the matrix shape.
- The [native callback API](docs/native_costs.md) uses the C ABI in `include/fastest_ot/cost_callback.h`. Examples live in `examples/native_costs/`.
- The POT and Bonneel reference implementations live under `include/pot/` and `include/bonneel_ot/`. Utilities include `utils/mapped_buffer.h` and `utils/timers.h`.

## Developer Workflows

### Building

- Source builds require a C++20 toolchain, CMake 3.28.3 or newer, and Python 3.10 or newer with development headers. CMake fetches pinned revisions of Highway, GoogleTest, emhash, and nanobind. OpenMP is optional and enables the Bonneel reference tests.
- C++ consumers link the `ot_core` CMake target. For Python development, `python -m pip install -e '.[dev]'` builds and installs the package with its test dependencies.
- Highway selects a SIMD target at runtime by default. `FASTEST_OT_NATIVE_TUNING=ON` uses compile-time SIMD selection and host tuning where supported. Use the default mode for distributable builds.
- Linux x86-64 has been tested. macOS, Windows, and Arm are best-effort targets pending verification.

### Testing and Profiling

Run these commands from the repository root.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFASTEST_OT_ENABLE_LARGE_TESTS=OFF
cmake --build build
cmake --build build --target generate_test_data
ctest --test-dir build --output-on-failure
PYTHONPATH="$PWD/build:$PWD/src" python -m pytest -q tests/python_bindings_test.py
```

- CTest discovers tests from `fastestOT_test`. The default fixture suite goes through 10K × 10K. Enable `FASTEST_OT_ENABLE_LARGE_TESTS` only for deliberate runs at 20K × 40K or above. Set a small `OMP_NUM_THREADS` when running the Bonneel tests on hosts with many cores.
- `generate_test_data` reuses existing fixtures and fills missing inputs and reference costs under the ignored `data/inst_N_M_Dd/` directories. Fixtures contain weights, coordinates, and reference objectives in `expected_*.bin`. Keep generated fixtures out of Git.
- `tests/native_costs_test.py` compiles a POSIX C test fixture and exercises the callback adapters. The `native-examples` extra supplies Cython and Numba. To run `tests/euclidean_kernels_test.py`, configure with `FASTEST_OT_BUILD_EUCLIDEAN_TESTS=ON` in an environment with these dependencies and build the optional helpers. Set `FASTEST_OT_TEST_BUILD` if they were built outside `build/`.
- Solver timing is off by default. Set `FASTEST_OT_ENABLE_PROFILING=ON` to collect phase timings with `utils/timers.h`.

## Project Conventions

- Group related statements with blank lines and structure test bodies as Given–When–Then.
- Use the Google-based `.clang-format` for C++. Use `#pragma once`, give each initialized variable its own declaration, and prefix private and protected methods with `_`. Use descriptive names and familiar abbreviations such as `src`, `tgt`, `idx`, and `dim`. Use structs for plain data with public fields.
- Keep solver implementations specialized and avoid unnecessary allocations or copies. Apply arc mixing or flow matrix compaction only when explicitly requested.

## Release References

- Follow the [release checklist](README.md#before-publishing-the-source) and see [`LICENSE.md`](LICENSE.md) for the project's MIT license. The reference solvers carry their license notices in their respective directories.
- See [`DESIGN.md`](DESIGN.md) for design history and [`designs/`](designs/) for focused architecture notes and benchmark findings.
