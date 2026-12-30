"""Compare FastestOT with POT sparse EMD on the same allowed routes.

Run with PYTHONPATH=build:src python benchmarks/sparse.py after building
the extension and installing SciPy and POT with sparse EMD support.
Inputs are generated outside the timer. Times include Python input conversion,
solver construction, solve and objective retrieval. Each case warms up once.
"""

import argparse
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

import fastest_ot as fot


def pot_instance(m, seed):
    # Reproduce PythonOT/POT test/test_ot.py::_get_sparse_test_matrices.
    rng = np.random.RandomState(seed)
    n = 100
    dense = rng.rand(n, m)
    mask = np.zeros((n, m), dtype=bool)
    for i in range(n):
        mask[i, rng.choice(m, 2, replace=False)] = True
    for j in range(m):
        mask[rng.choice(n, 2, replace=False), j] = True
    costs = csr_matrix(dense * mask)
    dense[~mask] = n + m + 1.0
    return np.full(n, 1 / n), np.full(m, 1 / m), costs, dense


def pot_circles():
    # POT examples/plot_sparse_emd.py uses eight angular neighbors in each
    # cluster of 25, then assigns Euclidean costs to those routes.
    from scipy.spatial.distance import cdist

    rng = np.random.default_rng(0)
    n = 200
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    circle = np.column_stack((np.cos(theta), np.sin(theta)))
    x = circle + rng.normal(scale=.06, size=(n, 2))
    y = 2 * circle + rng.normal(scale=.06, size=(n, 2))
    angles = np.arctan2(x[:, 1], x[:, 0])[:, None] - np.arctan2(y[:, 1], y[:, 0])
    distance = np.abs(np.angle(np.exp(1j * angles)))
    labels = np.arange(n) // 25
    distance[labels[:, None] != labels] = np.inf
    neighbors = np.argsort(distance, axis=1)[:, :8]
    rows = np.repeat(np.arange(n), 8)
    cols = neighbors.ravel()
    distances = cdist(x, y)
    costs = csr_matrix((distances[rows, cols], (rows, cols)), shape=(n, n))
    dense = np.full((n, n), n * distances.max() + 1.)
    dense[rows, cols] = distances[rows, cols]
    return np.full(n, 1 / n), np.full(n, 1 / n), costs, dense


def instance(n, degree, banded, *, make_dense=True):
    rng = np.random.default_rng(42)
    columns = np.empty((n, degree), dtype=np.int32)
    if banded:
        columns[:] = (np.arange(n)[:, None] + np.arange(degree)) % n
    else:
        for i in range(n):
            neighbors = rng.choice(n - 1, degree - 1, replace=False)
            columns[i, 0] = i
            columns[i, 1:] = neighbors + (neighbors >= i)
    columns.sort(axis=1)
    values = rng.random(n * degree)
    costs = csr_matrix((values, columns.ravel(), np.arange(n + 1) * degree),
                       shape=(n, n))
    dense = None
    if make_dense:
        # The diagonal guarantees a feasible assignment costing at most n.
        dense = np.full((n, n), n + 1.0)
        dense[np.arange(n)[:, None], columns] = values.reshape(n, degree)
    return np.ones(n), np.ones(n), costs, dense


def measure(method, weights, demands, costs, dense, limit=5_000_000):
    targets = -demands
    start = perf_counter()
    if method == "pot":
        objective, log = ot.emd2(weights, demands, costs, log=True,
                                 numItermax=limit)
        if log["warning"] is not None:
            raise RuntimeError(log["warning"])
    else:
        matrix = fot.build_sparse_cost_kernel(costs) if method == "csr" else dense
        solver = fot.DenseNetworkSimplex(weights, targets, matrix)
        status = solver.run(limit)
        if status != fot.ProblemType.OPTIMAL.value:
            raise RuntimeError(f"{method} returned {status}")
        objective = solver.objective_value()
    return (perf_counter() - start) * 1000, objective


def large_case(args):
    """Run one solver in isolation so that peak RSS includes the input."""
    import resource

    n = 100_000
    if not 1 <= args.degree <= n:
        raise ValueError("invalid row degree")
    data = instance(n, args.degree, args.banded, make_dense=False)
    print(args.large, n, data[2].nnz, "stored routes", flush=True)
    if args.large == "csr":
        weights, demands, costs, _ = data
        targets = -demands
        start = perf_counter()
        kernel = fot.build_sparse_cost_kernel(costs)
        solver = fot.DenseNetworkSimplex(
            weights, targets, kernel, sparse_pricing_multiplier=args.multiplier,
        )
        ready = perf_counter()
        warm = solver.pivot_count()
        print(f"Setup {ready - start:.4f} s, warm-start pivots {warm}", flush=True)
        limit = 100_000_000
        batch = 100_000
        for pivots in range(batch, limit + 1, batch):
            status = solver.run(batch)
            if status != fot.ProblemType.MAX_ITER_REACHED.value:
                break
            print(f"{pivots:,} main pivots in {perf_counter() - ready:.2f} s",
                  flush=True)
        objective = solver.objective_value()
        end = perf_counter()
        print(f"Solve {end - ready:.4f} s, main pivots {solver.pivot_count() - warm}, "
              f"total pivots {solver.pivot_count()}", flush=True)
        if status != fot.ProblemType.OPTIMAL.value:
            raise RuntimeError(f"FastestOT returned {status}")
        ms = (end - start) * 1000
    else:
        ms, objective = measure(args.large, *data, limit=100_000_000)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"{ms / 1000:.4f} s, objective {objective:.14g}, peak RSS {peak:.1f} MiB (Linux)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dense-only", action="store_true")
    mode.add_argument("--large", choices=("csr", "pot"), help="one sparse 100K solve")
    parser.add_argument("--multiplier", type=int, help="pricing multiplier for --large csr")
    parser.add_argument("--degree", type=int, default=8)
    parser.add_argument("--banded", action="store_true")
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    methods = ["dense"]
    if args.runs < 1:
        parser.error("--runs must be positive")
    if not args.dense_only:
        import ot

        methods.extend(["csr", "pot"])
    if args.large:
        large_case(args)
        raise SystemExit
    cases = [(256, 8), (1024, 8), (1024, 64), (1024, 256),
             (4096, 8), (4096, 64), (4096, 164)]
    problems = [("POT", pot_instance, (100, 42)), ("POT", pot_instance, (150, 43))]
    problems.append(("circles", pot_circles, ()))
    problems.extend(("random", instance, (n, k, False)) for n, k in cases)
    problems.append(("banded", instance, (4096, 8, True)))
    for name, generate, parameters in problems:
        data = generate(*parameters)
        graph = data[2]
        samples = {method: [] for method in methods}
        for rep in range(args.runs + 1):
            objectives = []
            shift = rep % len(methods)
            for method in methods[shift:] + methods[:shift]:
                ms, value = measure(method, *data)
                objectives.append(value)
                if rep:
                    samples[method].append(ms)
            np.testing.assert_allclose(objectives, objectives[0], rtol=1e-10)
        times = {k: round(float(np.median(v)), 3) for k, v in samples.items()}
        density = graph.nnz / np.prod(graph.shape)
        print(name, graph.shape, graph.nnz, f"{density:.3%}", times, flush=True)
        del data
