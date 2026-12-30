#!/usr/bin/env python3
"""
Test suite for fastest_ot Python bindings
"""

import numpy as np
import pytest

import _fastest_ot
from fastest_ot import DenseNetworkSimplex, ProblemType, build_cost_kernel


def dense_test_flow(solver, expected_shape):
    rows, cols, values, shape = solver.flow_matrix()
    assert shape == expected_shape
    assert rows.dtype == cols.dtype == np.dtype(np.intp)
    assert values.dtype == np.dtype(np.float64)
    assert rows.ndim == 1
    assert rows.shape == cols.shape == values.shape
    assert np.all((0 <= rows) & (rows < shape[0]))
    assert np.all((0 <= cols) & (cols < shape[1]))
    assert len(set(zip(rows, cols))) == values.size
    assert np.all(values != 0)
    dense = np.zeros(shape)
    dense[rows, cols] = values
    return dense


def assert_optimal(solver, flows, costs):
    num_sources, num_targets = costs.shape
    potentials = np.asarray(solver.potentials())
    assert potentials.shape == (num_sources + num_targets,)
    reduced_costs = costs + potentials[:num_sources, None] - potentials[None, num_sources:]
    assert np.all(flows >= -1e-10)
    assert np.all(reduced_costs >= -1e-10)
    np.testing.assert_allclose(reduced_costs[flows > 1e-10], 0, atol=1e-10)
    np.testing.assert_allclose(solver.objective_value(), np.sum(flows * costs), atol=1e-10)


def test_optional_pivots_solve_degenerate_problems():
    rng = np.random.default_rng(42)
    for size in (7, 19, 53):
        costs = rng.integers(0, 5, (size, size)).astype(float)
        weights = np.ones(size)
        weights[::5] = 0
        baseline = DenseNetworkSimplex(weights, -weights, costs)
        assert baseline.run(10000) == ProblemType.OPTIMAL.value
        reference = baseline.objective_value()

        for shift, early in ((False, True), (True, False), (True, True)):
            solver = DenseNetworkSimplex(
                weights, -weights, costs,
                shift_smaller_side=shift, early_exit_zero_flow=early,
            )
            assert solver.run(10000) == ProblemType.OPTIMAL.value
            flows = dense_test_flow(solver, costs.shape)
            assert_optimal(solver, flows, costs)
            # Parallel pricing can select different optimal bases on tied costs.
            np.testing.assert_array_equal(flows.sum(axis=0), weights)
            np.testing.assert_array_equal(flows.sum(axis=1), weights)
            assert solver.objective_value() == reference


@pytest.mark.parametrize("scale", [1., 1e5])
def test_optional_pivots_with_fractional_demands(scale):
    rng = np.random.default_rng(26)
    sources = np.array([.5, 1.5, 1., 2.])
    targets = np.array([-1., -.25, -.75, -1.5, -1.5])
    x = scale * rng.random((4, 2))
    y = scale * rng.random((5, 2))
    costs = np.linalg.norm(x[:, None] - y, axis=2)
    kernel = build_cost_kernel(x, y, metric="euclidean")

    solver = DenseNetworkSimplex(
        sources, targets, kernel, shift_smaller_side=True, early_exit_zero_flow=True,
    )
    assert solver.run(1000) == ProblemType.OPTIMAL.value
    flows = dense_test_flow(solver, costs.shape)
    np.testing.assert_allclose(flows.sum(axis=1), sources)
    np.testing.assert_allclose(flows.sum(axis=0), -targets)
    assert_optimal(solver, flows, costs)


def test_basic_solve():
    """Test basic solver functionality with a small problem"""
    # Simple 3x3 problem
    num_sources, num_targets = 3, 3
    sources = np.array([1.0, 1.0, 1.0])
    targets = np.array([-1.0, -1.0, -1.0])
    
    # Simple cost matrix (Euclidean-like)
    costs = np.array([
        [0.0, 1.0, 2.0],
        [1.0, 0.0, 1.0],
        [2.0, 1.0, 0.0],
    ], dtype=np.float64)
    
    # Create solver
    solver = _fastest_ot.DenseNetworkSimplex(sources, targets, costs)
    
    # Run solver
    status = solver.run()
    print(f"Solver status: {status} (0=INFEASIBLE, 1=OPTIMAL, 2=UNBOUNDED, 3=MAX_ITER_REACHED)")
    assert status == 1, f"Expected OPTIMAL (1), got {status}"
    
    # Get results
    flows = dense_test_flow(solver, (num_sources, num_targets))
    print(f"Flow matrix shape: {flows.shape}")
    assert flows.shape == (3, 3), f"Expected shape (3, 3), got {flows.shape}"
    
    # Check flow conservation
    row_sums = flows.sum(axis=1)
    col_sums = flows.sum(axis=0)
    print(f"Row sums (should be ~[1, 1, 1]): {row_sums}")
    print(f"Col sums (should be ~[1, 1, 1]): {col_sums}")
    
    np.testing.assert_array_almost_equal(row_sums, [1.0, 1.0, 1.0], decimal=5)
    np.testing.assert_array_almost_equal(col_sums, [1.0, 1.0, 1.0], decimal=5)
    
    assert_optimal(solver, flows, costs)
    assert solver.flow(0, 0) == 1
    assert solver.flow(0, 1) == 0
    with np.testing.assert_raises(IndexError):
        solver.flow(-1, 0)
    with np.testing.assert_raises(IndexError):
        solver.flow(0, num_targets)

    print("✓ test_basic_solve PASSED")


def test_unbalanced_rejection():
    """Test that unbalanced problems are detected"""
    sources = np.array([1.0, 2.0])
    targets = np.array([-1.0, -1.0])
    costs = np.eye(2, dtype=np.float64)

    with np.testing.assert_raises_regex(ValueError, "unbalanced transport"):
        _fastest_ot.DenseNetworkSimplex(sources, targets, costs)


def test_invalid_dimensions():
    values = np.ones(1)
    costs = np.ones((1, 1))
    with np.testing.assert_raises_regex(ValueError, "positive"):
        _fastest_ot.DenseNetworkSimplex(np.empty(0), -values, np.empty((0, 1)))
    with np.testing.assert_raises_regex(ValueError, "positive"):
        _fastest_ot.DenseNetworkSimplex(values, np.empty(0), np.empty((1, 0)))
    with np.testing.assert_raises_regex(ValueError, "costs shape"):
        _fastest_ot.DenseNetworkSimplex(values, -np.ones(2), costs)
    with np.testing.assert_raises_regex(ValueError, "costs shape"):
        _fastest_ot.DenseNetworkSimplex(np.ones(2), -values, costs)


def test_transport_matrix():
    """Test on a small transport problem"""
    # 2 sources, 2 targets
    num_sources, num_targets = 2, 2
    sources = np.array([3.0, 4.0])
    targets = np.array([-2.0, -5.0])
    
    # Distance-like costs
    costs = np.array([
        [1.0, 4.0],
        [5.0, 2.0],
    ], dtype=np.float64)
    
    solver = _fastest_ot.DenseNetworkSimplex(sources, targets, costs)
    status = solver.run()
    
    assert status == 1, f"Expected OPTIMAL, got status {status}"
    
    flows = dense_test_flow(solver, (num_sources, num_targets))
    print(f"Transport flows:\n{flows}")
    
    # Verify conservation
    row_sums = flows.sum(axis=1)
    col_sums = flows.sum(axis=0)
    
    np.testing.assert_array_almost_equal(row_sums, [3.0, 4.0], decimal=5)
    np.testing.assert_array_almost_equal(col_sums, [2.0, 5.0], decimal=5)
    
    assert_optimal(solver, flows, costs)
    assert solver.flow(0, 1) == 1
    assert solver.flow(1, 0) == 0

    print("✓ test_transport_matrix PASSED")


def test_larger_problem():
    """Test with a larger rectangular problem"""
    num_sources, num_targets = 10, 12
    np.random.seed(42)
    
    # Random supplies and demands (balanced)
    sources = np.random.rand(num_sources)
    targets = -sources.sum() / num_targets * np.ones(num_targets)
    
    # Random costs
    costs = np.random.rand(num_sources, num_targets)
    
    solver = _fastest_ot.DenseNetworkSimplex(sources, targets, costs)
    assert (solver.n1(), solver.n2()) == (num_sources, num_targets)
    status = solver.run()
    
    assert status == 1, f"Expected OPTIMAL, got status {status}"
    
    flows = dense_test_flow(solver, (num_sources, num_targets))
    
    # Verify conservation
    row_sums = flows.sum(axis=1)
    col_sums = flows.sum(axis=0)
    
    np.testing.assert_array_almost_equal(row_sums, sources, decimal=10)
    np.testing.assert_array_almost_equal(col_sums, -targets, decimal=10)
    
    assert_optimal(solver, flows, costs)
    print("✓ test_larger_problem PASSED (10x12 problem solved)")


def test_lazy_coordinate_metrics_match_eager():
    # Given a rectangular problem and independently computed cost matrices
    sources = np.array([2.0, 1.0])
    targets = np.array([-1.0, -1.0, -1.0])
    src_coords = np.array([[0.0, 0.0], [3.0, 4.0]])
    tgt_coords = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 6.0]])
    delta = src_coords[:, None, :] - tgt_coords[None, :, :]
    squared = np.square(delta).sum(axis=2)
    costs_by_metric = {
        "euclidean": np.sqrt(squared),
        "squared_euclidean": squared,
        "l1": np.abs(delta).sum(axis=2),
    }

    # When solving each metric with both cost input paths
    for metric, costs in costs_by_metric.items():
        eager = DenseNetworkSimplex(sources, targets, costs)
        kernel = build_cost_kernel(src_coords, tgt_coords, metric=metric)
        lazy = DenseNetworkSimplex(sources, targets, kernel=kernel)
        assert eager.run() == lazy.run() == ProblemType.OPTIMAL.value

        # Then the lazy result matches the eager objective and satisfies the marginals
        np.testing.assert_allclose(lazy.objective_value(), eager.objective_value())
        flows = dense_test_flow(lazy, (2, 3))
        np.testing.assert_allclose(flows.sum(axis=1), sources)
        np.testing.assert_allclose(flows.sum(axis=0), -targets)
        assert_optimal(lazy, flows, costs)


def test_built_kernel_default_lifetime_and_reuse():
    # Given two source points and one target point with Euclidean costs 5 and 0
    src_coords = np.array([[0.0, 0.0], [3.0, 4.0]])
    tgt_coords = np.array([[3.0, 4.0]])
    src_coords.setflags(write=False)

    # When building with the default metric, mutating the target, and reusing the kernel
    kernel = build_cost_kernel(src_coords, tgt_coords)
    tgt_coords.fill(0)
    first = DenseNetworkSimplex(np.array([1.0, 0.0]), np.array([-1.0]), kernel=kernel)
    second = DenseNetworkSimplex(np.array([0.0, 2.0]), np.array([-2.0]), kernel=kernel)
    assert first.run() == second.run() == ProblemType.OPTIMAL.value

    # Then both solves use the kernel's copy of the original coordinates
    np.testing.assert_allclose(first.objective_value(), 5.0)
    np.testing.assert_allclose(second.objective_value(), 0.0)


def test_build_cost_kernel_rejects_invalid_inputs():
    # Given a valid one-point coordinate array
    points = np.zeros((1, 2))

    # When building a kernel with invalid coordinates, shapes, or metric
    # Then construction raises ValueError
    with np.testing.assert_raises_regex(ValueError, "positive"):
        build_cost_kernel(np.empty((0, 2)), points)
    with np.testing.assert_raises_regex(ValueError, "positive"):
        build_cost_kernel(points, np.empty((0, 2)))
    with np.testing.assert_raises_regex(ValueError, "dimensions must match"):
        build_cost_kernel(points, np.zeros((1, 3)))
    with np.testing.assert_raises_regex(ValueError, "dimensions must match"):
        build_cost_kernel(points[:, :0], points[:, :0])
    with np.testing.assert_raises_regex(ValueError, "coordinates must be finite"):
        build_cost_kernel(points, np.full((1, 2), np.nan))
    with np.testing.assert_raises_regex(ValueError, "metric must be"):
        build_cost_kernel(points, points, metric="cosine")


def test_kernel_dimension_mismatch_rejected():
    # Given a kernel built for two sources and three targets
    kernel = build_cost_kernel(np.zeros((2, 2)), np.zeros((3, 2)))

    # When constructing a solver whose weights do not match those counts
    # Then construction raises ValueError
    with np.testing.assert_raises_regex(ValueError, "kernel dimensions"):
        DenseNetworkSimplex(np.ones(1), -np.ones(3), kernel=kernel)
    with np.testing.assert_raises_regex(ValueError, "kernel dimensions"):
        DenseNetworkSimplex(np.ones(2), -np.ones(2), kernel=kernel)


def test_enum_values():
    """Test that ProblemType enum is accessible"""
    print(f"ProblemType.INFEASIBLE = {_fastest_ot.ProblemType.INFEASIBLE}")
    print(f"ProblemType.OPTIMAL = {_fastest_ot.ProblemType.OPTIMAL}")
    print(f"ProblemType.UNBOUNDED = {_fastest_ot.ProblemType.UNBOUNDED}")
    print(f"ProblemType.MAX_ITER_REACHED = {_fastest_ot.ProblemType.MAX_ITER_REACHED}")
    
    # nanobind enums can be compared directly
    assert _fastest_ot.ProblemType.OPTIMAL == _fastest_ot.ProblemType.OPTIMAL
    print("✓ test_enum_values PASSED")


if __name__ == '__main__':
    print("Running Python bindings tests...\n")
    
    test_enum_values()
    print()
    
    test_basic_solve()
    print()
    
    test_transport_matrix()
    print()
    
    test_larger_problem()
    print()
    
    test_unbalanced_rejection()
    test_invalid_dimensions()
    test_lazy_coordinate_metrics_match_eager()
    test_built_kernel_default_lifetime_and_reuse()
    test_build_cost_kernel_rejects_invalid_inputs()
    test_kernel_dimension_mismatch_rejected()
    print()
    
    print("\n✅ All tests passed!")
