#!/usr/bin/env python3
"""
Test suite for fastest_ot Python bindings
"""

import numpy as np

import _fastest_ot
from fastest_ot import DenseNetworkSimplex, ProblemType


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
        lazy = DenseNetworkSimplex(
            sources, targets, src_coords, tgt_coords, metric=metric
        )
        assert eager.run() == lazy.run() == ProblemType.OPTIMAL.value

        # Then the lazy result matches the eager objective and satisfies the marginals
        np.testing.assert_allclose(lazy.objective_value(), eager.objective_value())
        flows = dense_test_flow(lazy, (2, 3))
        np.testing.assert_allclose(flows.sum(axis=1), sources)
        np.testing.assert_allclose(flows.sum(axis=0), -targets)
        assert_optimal(lazy, flows, costs)


def test_lazy_coordinates_default_and_lifetime():
    # Given two points a Euclidean distance of five apart
    supply = np.ones(1)
    src_coords = np.array([[0.0, 0.0]])
    tgt_coords = np.array([[3.0, 4.0]])
    src_coords.setflags(write=False)

    # When constructing with the default metric and editing the original target
    solver = DenseNetworkSimplex(supply, -supply, src_coords, tgt_coords)
    tgt_coords.fill(0)
    status = solver.run()

    # Then the solver uses its own copy of the original coordinates
    assert status == ProblemType.OPTIMAL.value
    np.testing.assert_allclose(solver.objective_value(), 5.0)


def test_lazy_coordinates_reject_invalid_inputs():
    # Given one unit of mass and a valid one-point coordinate array
    supply = np.ones(1)
    points = np.zeros((1, 2))

    # When constructing with invalid coordinate arrays or a metric name
    # Then construction raises ValueError
    with np.testing.assert_raises_regex(ValueError, "coordinate row counts"):
        DenseNetworkSimplex(supply, -supply, np.zeros((2, 2)), points)
    with np.testing.assert_raises_regex(ValueError, "coordinate row counts"):
        DenseNetworkSimplex(supply, -supply, points, np.zeros((2, 2)))
    with np.testing.assert_raises_regex(ValueError, "dimensions must match"):
        DenseNetworkSimplex(supply, -supply, points, np.zeros((1, 3)))
    with np.testing.assert_raises_regex(ValueError, "dimensions must match"):
        DenseNetworkSimplex(supply, -supply, points[:, :0], points[:, :0])
    with np.testing.assert_raises_regex(ValueError, "coordinates must be finite"):
        DenseNetworkSimplex(supply, -supply, points, np.full((1, 2), np.nan))
    with np.testing.assert_raises_regex(ValueError, "metric must be"):
        DenseNetworkSimplex(supply, -supply, points, points, metric="cosine")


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
    test_lazy_coordinates_default_and_lifetime()
    test_lazy_coordinates_reject_invalid_inputs()
    print()
    
    print("\n✅ All tests passed!")
