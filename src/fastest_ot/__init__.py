"""
fastest_ot: High-performance network simplex solver for optimal transport

This module provides Python bindings to the C++ fastestOT library,
a clean-sheet implementation of network simplex algorithms optimized
for dense optimal transport problems.

Example usage:
    >>> import numpy as np
    >>> from fastest_ot import DenseNetworkSimplex
    >>> 
    >>> # Create a simple problem
    >>> num_sources, num_targets = 3, 3
    >>> sources = np.array([1.0, 1.0, 1.0])
    >>> targets = np.array([-1.0, -1.0, -1.0])
    >>> costs = np.random.rand(num_sources, num_targets)
    >>> 
    >>> # Solve
    >>> solver = DenseNetworkSimplex(sources, targets, costs)
    >>> status = solver.run()
    >>> 
    >>> # Get results
    >>> rows, cols, values, shape = solver.flow_matrix()
    >>> objective = solver.objective_value()
"""

__version__ = "0.1.3"
__all__ = [
    "DenseNetworkSimplex",
    "ProblemType",
    "NativeCostKernel",
    "build_cost_kernel",
    "build_sparse_cost_kernel",
    "get_include",
]

from pathlib import Path

# Respect installed extensions and explicit PYTHONPATH before a local fallback.
try:
    from _fastest_ot import DenseNetworkSimplex, ProblemType, build_cost_kernel
except ModuleNotFoundError as error:
    if error.name != "_fastest_ot":
        raise
    import sys
    build_dir = Path(__file__).resolve().parents[2] / "build"
    if not build_dir.is_dir():
        raise ImportError("Build fastest_ot first with pip install -e .") from error
    sys.path.append(str(build_dir))
    from _fastest_ot import DenseNetworkSimplex, ProblemType, build_cost_kernel

from .native_costs import NativeCostKernel


def build_sparse_cost_kernel(costs):
    """Build a kernel from a SciPy CSR or COO cost matrix. Missing routes are forbidden.

    Stored zeros are allowed. Each route must have one finite, nonnegative
    cost. Sorted CSR with contiguous float64 costs and int32 or int64 indices
    is borrowed. Keep the buffers unchanged while the kernel or solver is in use.
    COO conversion, sorting and incompatible buffers require copies.
    """
    import numpy as np
    from _fastest_ot import _build_csr_kernel

    if getattr(costs, "format", None) not in ("csr", "coo") or costs.ndim != 2:
        raise TypeError("expected a two-dimensional SciPy CSR or COO matrix")
    if np.iscomplexobj(costs.data):
        raise ValueError("sparse costs must be real")
    if costs.format == "coo":
        # SciPy merges repeated coordinates during conversion. Reject a
        # changed entry count so the solver never uses a summed route cost.
        stored = costs.nnz
        costs = costs.tocsr()
        if costs.nnz != stored:
            raise ValueError("sparse route coordinates must be unique")
    if not costs.has_sorted_indices:
        costs = costs.sorted_indices()

    def indices(array):
        dtype = array.dtype if array.dtype in (np.int32, np.int64) else np.int64
        return np.require(array, dtype=dtype, requirements=["C", "A"])

    values = np.require(costs.data, dtype=np.float64, requirements=["C", "A"])
    return _build_csr_kernel(
        *costs.shape, indices(costs.indptr), indices(costs.indices), values
    )


def get_include():
    """Directory containing fastest_ot/cost_callback.h for native extensions."""
    installed = Path(__file__).resolve().parent / "include"
    if installed.is_dir():
        return str(installed)
    return str(Path(__file__).resolve().parents[2] / "include")
