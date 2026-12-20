"""Correctness of native Euclidean kernels and external callback examples."""
import os
from pathlib import Path

import numpy as np
import pytest

bridge = pytest.importorskip("_euclidean_test")
pytest.importorskip("numba")
from fastest_ot import DenseNetworkSimplex
from examples.native_costs.euclidean import entrypoints, make_kernel, pack_points

BUILD = Path(os.environ.get("FASTEST_OT_TEST_BUILD", "build")).resolve()


@pytest.fixture(scope="module")
def callbacks():
    return entrypoints(BUILD)


@pytest.mark.parametrize("dims", [1, 2, 3, 4, 5, 10, 16, 32, 64, 128])
def test_all_backends_tails_offsets_and_scalar(dims, callbacks):
    from examples.native_costs.euclidean.numba_kernel import make_unrolled

    # Given: all implementations are given the same padded coordinates.
    unrolled = make_unrolled(dims)
    callbacks = dict(callbacks, numba_unrolled=(unrolled.address, (unrolled,)))
    rng = np.random.default_rng(314 + dims)
    sources, targets = rng.normal(size=(17, dims)), rng.normal(size=(1037, dims))
    context, bound = pack_points(sources, targets, bridge.simd_lanes)
    assert context.ctypes.data % 64 == 0
    native = bridge.Kernel(sources, targets)
    kernels = {name: bridge.Kernel(address, context.ctypes.data, native.bound,
                                   17, 1037, (context, owners))
               for name, (address, owners) in callbacks.items()}
    kernels.update(native=native, native_callback=bridge.Kernel.proxy(native))

    # When: each implementation fills row slices, including scalar and tail cases.
    for row in [0, 8, 16]:
        for count in [0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65,
                      127, 128, 129, 1024, 1037]:
            begin = 0 if count == 1037 else 7
            reference = np.linalg.norm(sources[row] - targets[begin:begin+count], axis=1)
            for kernel in kernels.values():
                storage = np.full(count + 2, -42.0)
                kernel.fill(row, begin, storage[1:-1])

                # Then: values match the reference and the guard entries survive.
                np.testing.assert_allclose(
                    storage[1:-1], reference, rtol=4e-15, atol=3e-15,
                )
                assert storage[0] == storage[-1] == -42
                if count == 1:
                    assert kernel.arc(row, begin) == pytest.approx(reference[0], rel=4e-15, abs=3e-15)
    assert bound == pytest.approx(native.bound, rel=3e-15)


@pytest.mark.parametrize("backend", ["c", "cpp", "cython", "numba", "numba_unrolled"])
@pytest.mark.parametrize("dims", [2, 3, 10])
def test_production_api_matches_precomputed_costs(backend, dims):
    # Given: eager and lazy solvers use the same transport problem.
    rng = np.random.default_rng(31 + dims)
    source, target = rng.normal(size=(19, dims)), rng.normal(size=(131, dims))
    kernel = make_kernel(backend, source, target, BUILD, bridge.simd_lanes)
    supplies, demands = np.full(19, 1/19), np.full(131, -1/131)
    cost = np.linalg.norm(source[:, None, :] - target[None, :, :], axis=2)
    lazy = DenseNetworkSimplex(supplies, demands, kernel=kernel)
    eager = DenseNetworkSimplex(supplies, demands, cost)

    # When: both solvers run to completion.
    lazy_status = lazy.run()
    eager_status = eager.run()

    # Then: the objectives agree and the lazy flow transports all mass.
    assert lazy_status == eager_status == 1
    assert lazy.objective_value() == pytest.approx(eager.objective_value(), rel=1e-11)
    rows, cols, values, shape = lazy.flow_matrix()
    flow = np.zeros(shape)
    flow[rows, cols] = values
    np.testing.assert_allclose(flow.sum(axis=0), -demands, atol=1e-14)
    np.testing.assert_allclose(flow.sum(axis=1), supplies, atol=1e-14)


@pytest.mark.parametrize("dims", [3, 10])
def test_zero_points_and_range_validation(callbacks, dims):
    callbacks = entrypoints(BUILD, dimensions=dims)
    source, target = np.zeros((3, dims)), np.zeros((13, dims))
    context, bound = pack_points(source, target)
    assert bound == 0
    for address, owners in callbacks.values():
        kernel = bridge.Kernel(address, context.ctypes.data, bound, 3, 13, (context, owners))
        out = np.ones(13)
        kernel.fill(1, 0, out)
        assert not out.any()
        with pytest.raises(IndexError):
            kernel.fill(1, 1, out)


def test_kernel_validates_ranges_and_solves():
    source = np.array([[0.0, 0.0], [2.0, 0.0]])
    target = np.array([[0.0, 1.0], [2.0, 1.0]])
    kernel = bridge.Kernel(source, target)
    assert kernel.solve(np.ones(2), -np.ones(2)) == pytest.approx(2.0)
    assert kernel.arc(0, 0) == pytest.approx(1.0)
    assert kernel.arc(0, 1) == pytest.approx(np.sqrt(5.0))
    with pytest.raises(IndexError):
        kernel.fill(0, 1, np.empty(2))
    with pytest.raises(IndexError):
        kernel.arc(2, 0)


def test_input_shape_and_nonfinite_coordinates():
    with pytest.raises(ValueError):
        pack_points(np.empty((0, 2)), np.zeros((1, 2)))
    with pytest.raises(ValueError):
        pack_points(np.zeros((1, 2)), np.zeros((1, 3)))
    with pytest.raises(ValueError):
        pack_points(np.array([[np.nan]]), np.zeros((1, 1)))


def test_unrolled_callback_is_specialized_and_cached():
    from examples.native_costs.euclidean.numba_kernel import make_unrolled
    callback = make_unrolled(10)
    assert callback is make_unrolled(10)
    with pytest.raises(ValueError):
        make_unrolled(0)
    with pytest.raises(TypeError):
        make_unrolled(2.5)


@pytest.mark.parametrize("dims", [5, 10, 16, 64])
def test_tuned_native_solve_matches_independent_costs(dims):
    rng = np.random.default_rng(912+dims)
    source, target = rng.normal(size=(19, dims)), rng.normal(size=(131, dims))
    supplies, demands = np.full(19, 1/19), np.full(131, -1/131)
    costs = np.linalg.norm(source[:, None, :] - target[None, :, :], axis=2)
    eager = DenseNetworkSimplex(supplies, demands, costs)
    assert eager.run() == 1
    actual = bridge.Kernel(source, target).solve(supplies, demands)
    assert actual == pytest.approx(eager.objective_value(), rel=1e-11)
