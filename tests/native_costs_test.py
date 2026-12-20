"""Native ABI integration tests; optional Numba/Cython adapters use importorskip."""
import ctypes
import gc
import importlib
import itertools
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import weakref

import numpy as np
import pytest

from fastest_ot import DenseNetworkSimplex, NativeCostKernel
from fastest_ot.native_costs import _ARGUMENTS

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "native_costs"
sys.path.insert(0, str(EXAMPLES))
from common import ascii_bytes, pack_sequences


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    directory = tmp_path_factory.mktemp("native-costs-c")
    source = directory / "test_callbacks.c"
    source.write_text(r'''
#define _POSIX_C_SOURCE 200809L
#include <stdatomic.h>
#include <stdint.h>
#include <time.h>
static atomic_int armed, entered, released, observed, bad, batches, singles;
void arm_gate(void) { armed=1; entered=0; released=0; observed=0; }
int gate_entered(void) { return entered; }
int gate_released(void) { return observed; }
void release_gate(void) { released=1; }
int invalid_ranges(void) { return bad; }
int batch_calls(void) { return batches; }
int scalar_calls(void) { return singles; }
void matrix_slice(uint64_t i, uint64_t j, uint64_t count, double* out, void* ctx) {
  const double* matrix = (const double*)ctx;
  const uint64_t n = (uint64_t)matrix[0];
  const uint64_t m = (uint64_t)matrix[1];
  if (atomic_exchange(&armed, 0)) {
    entered=1;
    const struct timespec pause = {0, 1000000};
    for (int k=0; k<2000 && !released; ++k) nanosleep(&pause, 0);
    observed=released;
  }
  if (count == 1) ++singles;
  if (count > 1) ++batches;
  if (i >= n || j+count > m) {
    ++bad;
    for (uint64_t k=0; k<count; ++k) out[k]=0;
    return;
  }
  for (uint64_t k=0; k<count; ++k) out[k]=matrix[2+i*m+j+k];
}
''')
    output = directory / "callbacks.so"
    subprocess.run([
        os.environ.get("CC", "cc"), "-std=c11", "-O2", "-fPIC", "-shared",
        "-I" + str(ROOT / "include"), str(source),
        str(EXAMPLES / "levenshtein.c"), "-o", str(output),
    ], check=True, capture_output=True, text=True)
    return ctypes.CDLL(str(output))


@pytest.fixture(scope="module")
def cython_module(tmp_path_factory):
    pytest.importorskip("Cython")
    directory = tmp_path_factory.mktemp("native-costs-cython")
    for name in ["setup_cython.py", "levenshtein_cython.pyx", "levenshtein_impl.h"]:
        shutil.copy(EXAMPLES / name, directory)
    with (directory / "levenshtein_cython.pyx").open("a") as stream:
        stream.write("\ncdef api int wrong_signature(int value) noexcept nogil:\n    return value\n")
    subprocess.run([sys.executable, "setup_cython.py", "build_ext", "--inplace"],
                   cwd=directory, check=True, capture_output=True, text=True)
    sys.path.insert(0, str(directory))
    return importlib.import_module("levenshtein_cython")


def edit_distance(a, b):
    """Independent Python reference for expected matrices."""
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def matrix_for(sources, targets, normalized):
    return np.array([
        [edit_distance(a, b) / max(len(a), len(b), 1) if normalized
         else edit_distance(a, b) for b in targets] for a in sources
    ], dtype=np.float64)


def string_kernel(kind, sources, targets, normalized, library, request):
    context, bound = pack_sequences([ascii_bytes(text) for text in sources],
                                    [ascii_bytes(text) for text in targets], normalized)
    if kind == "c":
        return NativeCostKernel.from_ctypes(
            library.levenshtein_slice, max_cost=bound,
            user_data=context, owners=(library,)), context
    if kind == "cython":
        module = request.getfixturevalue("cython_module")
        return NativeCostKernel.from_cython(
            module, "levenshtein_slice", max_cost=bound, user_data=context), context
    pytest.importorskip("numba")
    module = importlib.import_module("levenshtein_numba")
    return NativeCostKernel.from_numba(
        module.levenshtein_slice, max_cost=bound, user_data=context), context


@pytest.mark.parametrize("kind", ["c", "cython", "numba"])
@pytest.mark.parametrize("normalized", [False, True])
def test_string_costs_match_eager_and_assignment(kind, normalized, library, request):
    strings = ["", "kitten", "na-ve", "ba"]
    targets = ["sitting", "", "naive", "b"]
    costs = matrix_for(strings, targets, normalized)
    kernel, _ = string_kernel(kind, strings, targets, normalized, library, request)
    supplies = np.full(4, 0.25)
    demands = -supplies.copy()
    lazy = DenseNetworkSimplex(supplies, demands, kernel=kernel)
    eager = DenseNetworkSimplex(supplies, demands, costs)
    assert lazy.run() == eager.run() == 1
    expected = min(sum(costs[i, p[i]] for i in range(4))
                   for p in itertools.permutations(range(4))) / 4
    assert lazy.objective_value() == pytest.approx(expected)
    assert lazy.objective_value() == pytest.approx(eager.objective_value())
    rows, cols, values, shape = lazy.flow_matrix()
    flow = np.zeros(shape)
    flow[rows, cols] = values
    np.testing.assert_allclose(flow.sum(axis=1), supplies)
    np.testing.assert_allclose(flow.sum(axis=0), -demands)
    assert np.sum(flow * costs) == pytest.approx(expected)
    if not normalized:
        assert costs.max() > 1  # No [0, 1] restriction.


@pytest.mark.parametrize("kind", ["c", "cython", "numba"])
def test_non_square_and_zero_cost_strings(kind, library, request):
    for sources, targets in [(["a", "ab"], ["", "b", "a"]), ([""], ["", ""])]:
        kernel, _ = string_kernel(kind, sources, targets, False, library, request)
        costs = matrix_for(sources, targets, False)
        n, m = costs.shape
        supply, demand = np.full(n, 1.0/n), np.full(m, -1.0/m)
        lazy = DenseNetworkSimplex(supply, demand, kernel=kernel)
        eager = DenseNetworkSimplex(supply, demand, costs)
        assert lazy.run() == eager.run() == 1
        assert lazy.objective_value() == pytest.approx(eager.objective_value())


@pytest.mark.parametrize("kind", ["c", "cython", "numba"])
def test_partial_rows_and_output_boundaries(kind, library, request):
    sources = ["", "kitten", "a"*256]
    targets = ["", "sitting", "kitten", "a"*255, "b"]
    kernel, context = string_kernel(kind, sources, targets, True, library, request)
    if kind == "c":
        address = ctypes.cast(library.levenshtein_slice, ctypes.c_void_p).value
    elif kind == "numba":
        address = importlib.import_module("levenshtein_numba").levenshtein_slice.address
    else:
        module = request.getfixturevalue("cython_module")
        capsule = module.__pyx_capi__["levenshtein_slice"]
        name = ctypes.pythonapi.PyCapsule_GetName(capsule)
        address = ctypes.pythonapi.PyCapsule_GetPointer(capsule, name)
    callback = ctypes.CFUNCTYPE(None, *_ARGUMENTS)(address)
    reference = matrix_for(sources, targets, True)
    for row in range(len(sources)):
        for start, count in [(0, 5), (1, 3), (4, 1), (5, 0)]:
            out = np.full(count+2, -123.0)
            pointer = ctypes.cast(out.ctypes.data + 8, ctypes.POINTER(ctypes.c_double))
            callback(row, start, count, pointer, context.ctypes.data)
            np.testing.assert_allclose(out[1:-1], reference[row, start:start+count])
            assert out[0] == out[-1] == -123.0


def table_kernel(library, matrix):
    context = np.concatenate(([matrix.shape[0], matrix.shape[1]], matrix.ravel()))
    kernel = NativeCostKernel.from_ctypes(library.matrix_slice,
                                        max_cost=float(matrix.max()),
                                        user_data=context, owners=(library,))
    return kernel, context


def test_native_and_input_lifetimes(library):
    matrix = np.array([[10.0, 2.0, 9.0], [4.0, 20.0, 7.0]])
    kernel, context = table_kernel(library, matrix)
    sources = np.array([2.0, 1.0])
    targets = np.array([-1.0, -1.0, -1.0])
    refs = [weakref.ref(x) for x in (kernel, context, sources, targets)]
    solver = DenseNetworkSimplex(sources, targets, kernel=kernel)
    del kernel, context, sources, targets
    gc.collect()
    assert all(ref() is not None for ref in refs)
    assert solver.run() == 1
    assert solver.objective_value() == pytest.approx(15.0)
    assert library.invalid_ranges() == 0
    assert library.batch_calls() > 0
    assert library.scalar_calls() > 0
    del solver
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_eager_inputs_are_retained():
    costs = np.array([[10.0, 1.0], [2.0, 10.0]])
    sources, targets = np.ones(2), -np.ones(2)
    refs = [weakref.ref(x) for x in (costs, sources, targets)]
    solver = DenseNetworkSimplex(sources, targets, costs)
    del costs, sources, targets
    gc.collect()
    assert all(ref() is not None for ref in refs)
    assert solver.run() == 1
    assert solver.objective_value() == pytest.approx(3.0)
    del solver
    gc.collect()
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("bound", [-1.0, float("nan"), float("inf")])
def test_invalid_bounds(bound, library):
    with pytest.raises(ValueError, match="max_cost"):
        NativeCostKernel.from_ctypes(library.matrix_slice, max_cost=bound)


def test_null_callback_and_initialization_validation(library):
    with pytest.raises(ValueError, match="null"):
        NativeCostKernel.from_address(0, max_cost=1)
    kernel, _ = table_kernel(library, np.zeros((2, 2)))
    with pytest.raises(ValueError, match="positive"):
        DenseNetworkSimplex(np.empty(0), -np.ones(2), kernel=kernel)
    with pytest.raises(ValueError, match="costs shape"):
        DenseNetworkSimplex(np.ones(1), -np.ones(2), np.zeros((2, 2)))
    overflowing = NativeCostKernel.from_ctypes(library.matrix_slice, max_cost=1e308)
    with pytest.raises(ValueError, match="overflows"):
        DenseNetworkSimplex(np.ones(2), -np.ones(2), kernel=overflowing)


def test_wrong_callback_signatures(cython_module):
    with pytest.raises(TypeError, match="ABI"):
        NativeCostKernel.from_cython(cython_module, "wrong_signature", max_cost=1)
    numba = pytest.importorskip("numba")
    @numba.cfunc("float64(float64)")
    def wrong(value):
        return value
    with pytest.raises(TypeError, match="ABI"):
        NativeCostKernel.from_numba(wrong, max_cost=1)


@pytest.mark.parametrize("operation", ["construct", "run", "objective"])
def test_gil_release_and_same_solver_guard(operation, library):
    kernel, _ = table_kernel(library, np.array([[9.0, 2.0], [3.0, 8.0]]))
    sources, targets = np.ones(2), -np.ones(2)
    solver = None
    if operation != "construct":
        solver = DenseNetworkSimplex(sources, targets, kernel=kernel)
        if operation == "objective":
            assert solver.run() == 1
    errors = []
    def release_from_python():
        deadline = time.monotonic() + 4
        while not library.gate_entered() and time.monotonic() < deadline:
            time.sleep(0.001)
        if not library.gate_entered():
            errors.append("callback did not enter gate")
        if solver is not None:
            try:
                solver.status()
                errors.append("concurrent access was not rejected")
            except RuntimeError as error:
                if "already in use" not in str(error):
                    errors.append(str(error))
        library.release_gate()
    library.arm_gate()
    thread = threading.Thread(target=release_from_python)
    thread.start()
    if operation == "construct":
        solver = DenseNetworkSimplex(sources, targets, kernel=kernel)
    elif operation == "run":
        solver.run()
    else:
        solver.objective_value()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert not errors
    assert library.gate_released() == 1, "Python was unable to run while native code held the GIL"


def test_example_length_limit():
    with pytest.raises(ValueError, match="256"):
        pack_sequences([ascii_bytes("a" * 257)], [ascii_bytes("b")])


def test_solver_blocks_stay_within_rows(library):
    rng = np.random.default_rng(42)
    matrix = rng.integers(0, 200, size=(2, 300)).astype(np.float64)
    kernel, _ = table_kernel(library, matrix)
    solver = DenseNetworkSimplex(np.array([150.0, 150.0]),
                                -np.ones(300), kernel=kernel)
    assert solver.run() == 1
    differences = matrix[0] - matrix[1]
    expected = matrix[1].sum() + np.sort(differences)[:150].sum()
    assert solver.objective_value() == pytest.approx(expected)
    assert library.invalid_ranges() == 0


def test_independent_solvers_can_run_concurrently(library):
    from concurrent.futures import ThreadPoolExecutor
    def solve(scale):
        matrix = np.array([[9.0, 2.0], [3.0, 8.0]]) * scale
        kernel, _ = table_kernel(library, matrix)
        solver = DenseNetworkSimplex(np.ones(2), -np.ones(2), kernel=kernel)
        assert solver.run() == 1
        return solver.objective_value()
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(solve, [1.0, 10.0]))
    assert results == pytest.approx([5.0, 50.0])


def test_missing_cost_bound_warns_and_scans(library):
    # Given: a callback is wrapped without a bound.
    matrix = np.array([[10.0, 2.0], [3.0, 20.0]])
    context = np.concatenate(([2.0, 2.0], matrix.ravel()))
    with pytest.warns(RuntimeWarning, match="scans all arc costs"):
        kernel = NativeCostKernel.from_ctypes(
            library.matrix_slice, user_data=context, owners=(library,),
        )

    # When: the lazy solver initializes and runs.
    solver = DenseNetworkSimplex(np.ones(2), -np.ones(2), kernel=kernel)
    status = solver.run()

    # Then: the computed bound permits the optimal assignment.
    assert status == 1
    assert solver.objective_value() == pytest.approx(5.0)
