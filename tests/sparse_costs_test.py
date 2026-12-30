"""Sparse support, including forbidden routes and explicitly stored zeros."""

import numpy as np
import pytest

from fastest_ot import DenseNetworkSimplex, ProblemType, build_sparse_cost_kernel

sp = pytest.importorskip("scipy.sparse")


@pytest.mark.parametrize("fmt", ["coo", "csr"])
def test_sparse_zero_and_missing_route(fmt):
    costs = sp.coo_array(([1., 0., 3.], ([1, 0, 0], [1, 0, 1])), shape=(2, 2))
    kernel = build_sparse_cost_kernel(costs.asformat(fmt))
    costs.data[:] = 99
    targets = np.array([-.5, -.5])

    solver = DenseNetworkSimplex(np.array([.6, .4]), targets, kernel)
    assert solver.run(100) == ProblemType.OPTIMAL.value
    assert solver.objective_value() == pytest.approx(.7)
    assert solver.flow(0, 0) == pytest.approx(.5)
    assert solver.flow(1, 0) == 0

    blocked = DenseNetworkSimplex(np.array([.4, .6]), targets, kernel)
    assert blocked.run(100) == ProblemType.INFEASIBLE.value


def test_empty_graph_and_single_demand():
    sources = np.array([0., 1.])
    targets = np.array([-1., 0., 0.])
    for costs in (sp.csr_matrix((2, 3)),
                  sp.csr_matrix(([1.], ([0], [0])), shape=(2, 3))):
        solver = DenseNetworkSimplex(sources, targets, build_sparse_cost_kernel(costs))
        assert solver.run(100) == ProblemType.INFEASIBLE.value


def test_sparse_input_validation():
    for value in (np.nan, np.inf, -1.):
        with pytest.raises(ValueError):
            build_sparse_cost_kernel(sp.csr_array([[value]]))
    for matrix in (sp.coo_matrix(([1., 2.], ([0, 0], [0, 0])), shape=(1, 1)),
                   sp.csr_array(([1., 2.], [0, 0], [0, 2]), shape=(1, 1))):
        with pytest.raises(ValueError, match="unique"):
            build_sparse_cost_kernel(matrix)
    with pytest.raises(ValueError, match="dimensions"):
        DenseNetworkSimplex(np.ones(2), -np.ones(2),
                            build_sparse_cost_kernel(sp.csr_matrix((2, 3))))


@pytest.mark.parametrize("multiplier", [None, 1, 16, 1000000])
def test_sparse_rectangular_transport_matches_dense_with_expensive_holes(multiplier):
    # The generated flow is feasible by construction. Integer costs bound
    # the price of any feasible plan below the penalty for one missing arc.
    rng = np.random.default_rng(42)
    graph = rng.random((23, 309)) < .07
    graph[:, 128:256] = False
    costs = rng.integers(0, 30, graph.shape).astype(float)
    rows, cols = graph.nonzero()
    sparse = sp.coo_matrix((costs[rows, cols], (rows, cols)), shape=graph.shape)
    sources = graph.sum(axis=1).astype(float)
    targets = -graph.sum(axis=0).astype(float)
    dense = np.where(graph, costs, 30 * len(rows) + 1.)

    reference = DenseNetworkSimplex(sources, targets, dense)
    solver = DenseNetworkSimplex(
        sources, targets, build_sparse_cost_kernel(sparse),
        sparse_pricing_multiplier=multiplier,
    )
    assert reference.run(100000) == solver.run(100000) == ProblemType.OPTIMAL.value
    assert solver.objective_value() == pytest.approx(reference.objective_value())
    i, j, flow, shape = solver.flow_matrix()
    assert shape == graph.shape
    assert graph[i, j].all()
    np.testing.assert_allclose(np.bincount(i, flow, len(sources)), sources)
    np.testing.assert_allclose(np.bincount(j, flow, len(targets)), -targets)

def test_pivot_count_includes_warm_start_and_resumes():
    costs = sp.csr_matrix([[1., 2., 3.], [8., 4., 9.], [7., 8., 5.]])
    weights = np.ones(3)
    solver = DenseNetworkSimplex(weights, -weights, build_sparse_cost_kernel(costs))
    warm = solver.pivot_count()
    assert warm > 0
    assert solver.run(1) == ProblemType.MAX_ITER_REACHED.value
    assert solver.pivot_count() == warm + 1
    assert solver.run(100) == ProblemType.OPTIMAL.value
    total = solver.pivot_count()
    assert solver.run(1) == ProblemType.OPTIMAL.value
    assert solver.pivot_count() == total


def test_invalid_pricing_multiplier():
    weights = np.ones(2)
    costs = np.eye(2)
    kernel = build_sparse_cost_kernel(sp.csr_matrix(costs))
    with pytest.raises(ValueError, match="positive"):
        DenseNetworkSimplex(weights, -weights, kernel, sparse_pricing_multiplier=0)
    with pytest.raises(ValueError, match="CSR"):
        DenseNetworkSimplex(weights, -weights, costs, sparse_pricing_multiplier=4)
