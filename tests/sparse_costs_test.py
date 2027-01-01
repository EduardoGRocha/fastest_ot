"""Sparse support, including forbidden routes and explicitly stored zeros."""

import gc
import weakref

import numpy as np
import pytest

from fastest_ot import DenseNetworkSimplex, ProblemType, build_sparse_cost_kernel

sp = pytest.importorskip("scipy.sparse")


@pytest.mark.parametrize("fmt", ["coo", "csr"])
def test_sparse_zero_and_missing_route(fmt):
    costs = sp.coo_array(([1., 0., 3.], ([1, 0, 0], [1, 0, 1])), shape=(2, 2))
    kernel = build_sparse_cost_kernel(costs.asformat(fmt))
    if fmt == "coo":
        costs.data[:] = 99
    targets = np.array([-.5, -.5])

    solver = DenseNetworkSimplex(np.array([.6, .4]), targets, kernel)
    assert solver.run(100) == ProblemType.OPTIMAL.value
    assert solver.objective_value() == pytest.approx(.7)
    assert solver.flow(0, 0) == pytest.approx(.5)
    assert solver.flow(1, 0) == 0

    blocked = DenseNetworkSimplex(np.array([.4, .6]), targets, kernel)
    assert blocked.run(100) == ProblemType.INFEASIBLE.value


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_csr_borrows_arrays_until_solver_is_released(dtype):
    # Given compatible CSR buffers of either supported index width
    matrix = sp.csr_array(np.eye(3))
    matrix.indptr = matrix.indptr.astype(dtype)
    matrix.indices = matrix.indices.astype(dtype)
    refs = [weakref.ref(a) for a in (matrix.indptr, matrix.indices, matrix.data)]

    # When both the matrix and the temporary kernel leave scope
    weights = np.ones(3)
    solver = DenseNetworkSimplex(weights, -weights, build_sparse_cost_kernel(matrix))
    del matrix
    gc.collect()

    # Then the solver owns references to all original buffers until destruction
    assert all(ref() is not None for ref in refs)
    assert solver.run() == ProblemType.OPTIMAL.value
    assert solver.objective_value() == pytest.approx(3.)
    del solver
    gc.collect()
    assert all(ref() is None for ref in refs)


def test_unsorted_csr_preserves_input_and_converts_only_incompatible_buffers():
    # Given an unsorted row with a stored zero and single-precision costs
    costs = sp.csr_array((np.array([3, 0, 1], dtype=np.float32),
                          [1, 0, 1], [0, 2, 3]), shape=(2, 2))
    kernel = build_sparse_cost_kernel(costs)
    np.testing.assert_array_equal(costs.indices, [1, 0, 1])

    # When solving after the temporary sorted arrays have left scope
    solver = DenseNetworkSimplex(np.array([.6, .4]), np.array([-.5, -.5]), kernel)

    # Then the zero-cost route is still available
    assert solver.run() == ProblemType.OPTIMAL.value
    assert solver.objective_value() == pytest.approx(.7)


def test_read_only_csr_with_strided_costs():
    # Given sorted CSR with read-only indices and a strided cost view
    costs = sp.csr_array(np.eye(2))
    costs.data = np.array([4., 10., 5., 10.])[::2]
    for buf in (costs.indptr, costs.indices, costs.data):
        buf.flags.writeable = False
    kernel = build_sparse_cost_kernel(costs)

    # When the converted values are used by a solver
    weights = np.ones(2)
    solver = DenseNetworkSimplex(weights, -weights, kernel)

    # Then only the two diagonal entries contribute
    assert solver.run() == ProblemType.OPTIMAL.value
    assert solver.objective_value() == pytest.approx(9.)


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


def test_sparse_rectangular_transport_matches_dense_with_expensive_holes():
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
    solver = DenseNetworkSimplex(sources, targets, build_sparse_cost_kernel(sparse))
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


@pytest.mark.parametrize("seed", range(12))
def test_masked_transport_matches_pot(seed):
    ot = pytest.importorskip("ot", minversion="0.9.7")
    from python_bindings_test import dense_test_flow, rectangular_transport

    # Given a dense case, keep a feasible plan and mask other routes at random.
    sources, targets, costs = rectangular_transport(seed)
    supply = np.r_[0., sources.cumsum()]
    demand = np.r_[0., (-targets).cumsum()]
    # Keep every pair of overlapping supply and demand intervals.
    feasible = (supply[:-1, None] < demand[1:]) & (demand[:-1] < supply[1:, None])
    mask = feasible | (np.random.default_rng(seed + 100).random(costs.shape) < .25)
    routes = sp.csr_matrix(np.where(mask, costs, 0.))

    # When solving the same allowed routes with both sparse solvers
    reference = ot.emd(sources, -targets, routes, numItermax=100000)
    solver = DenseNetworkSimplex(sources, targets, build_sparse_cost_kernel(routes))
    assert solver.run(100000) == ProblemType.OPTIMAL.value

    # Then both solvers agree on flows and cost for these tie-free cases.
    flow = dense_test_flow(solver, costs.shape)
    np.testing.assert_allclose(flow, reference.toarray(), rtol=0, atol=1e-10)
    assert not flow[~mask].any()
    assert solver.objective_value() == pytest.approx(reference.multiply(routes).sum())
