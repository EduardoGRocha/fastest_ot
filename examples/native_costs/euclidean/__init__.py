"""Optimized Euclidean C ABI kernels and their shared padded SoA encoding."""
import ctypes
import math
from pathlib import Path

import numpy as np
from fastest_ot import NativeCostKernel


from ..common import shared_library_path


def pack_points(sources, targets, lanes=8):
    sources = np.asarray(sources, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if (sources.ndim != 2 or targets.ndim != 2 or not sources.shape[0]
            or not targets.shape[0] or not sources.shape[1]
            or sources.shape[1] != targets.shape[1]):
        raise ValueError("nonempty point arrays with matching dimensions required")
    if not np.isfinite(sources).all() or not np.isfinite(targets).all():
        raise ValueError("coordinates must be finite")

    n, dims = sources.shape
    m = targets.shape[0]
    # Match the native 2*SIMD-lanes padding and guarantee 64-byte alignment even
    # on hosts with smaller vectors. Zero padding is never included in costs.
    block = math.lcm(8, 2 * lanes)
    source_stride = (n + block - 1) // block * block
    target_stride = (m + block - 1) // block * block

    words = 8 + dims * (source_stride + target_stride)
    allocation = np.empty(words * 8 + 63, dtype=np.uint8)
    start = (-allocation.ctypes.data) % 64
    context = allocation[start:start + words * 8].view(np.float64)
    context.fill(0)

    context.view(np.uint64)[:6] = [source_stride, target_stride, dims, n, m, words]
    context[8:8 + dims * source_stride].reshape(dims, source_stride)[:, :n] = sources.T
    context[8 + dims * source_stride:].reshape(dims, target_stride)[:, :m] = targets.T

    spans = np.maximum(sources.max(axis=0), targets.max(axis=0)) - np.minimum(
        sources.min(axis=0), targets.min(axis=0))
    bound = math.sqrt(sum(float(span) ** 2 for span in spans))
    if not math.isfinite(bound):
        raise ValueError("coordinate magnitudes overflow the cost bound")
    context.flags.writeable = False
    return context, bound


def entrypoints(library_dir, dimensions=None):
    """Return addresses and owners; imports/JIT compilation are setup work."""
    directory = Path(library_dir).resolve()
    result = {}
    for name in ("c", "cpp"):
        library = ctypes.CDLL(str(shared_library_path(directory, "euclidean_" + name)))
        function = library.euclidean_slice
        address = ctypes.cast(function, ctypes.c_void_p).value
        result[name] = (address, (library, function))
    import euclidean_cython
    if Path(euclidean_cython.__file__).resolve().parent != directory:
        raise RuntimeError("put the selected build directory first on PYTHONPATH")
    # This extraction is used only by the kernel tests. Production users
    # should use NativeCostKernel.from_cython, which validates the capsule ABI.
    capsule = euclidean_cython.__pyx_capi__["euclidean_slice"]
    get_name = ctypes.pythonapi.PyCapsule_GetName
    get_name.argtypes, get_name.restype = [ctypes.py_object], ctypes.c_char_p
    get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
    get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    get_pointer.restype = ctypes.c_void_p
    result["cython"] = (get_pointer(capsule, get_name(capsule)), (euclidean_cython, capsule))
    from .numba_kernel import euclidean_slice
    result["numba"] = (euclidean_slice.address, (euclidean_slice,))
    if dimensions is not None:
        from .numba_kernel import make_unrolled
        unrolled = make_unrolled(dimensions)
        result["numba_unrolled"] = (unrolled.address, (unrolled,))
    return result


def make_kernel(backend, sources, targets, library_dir, lanes=8):
    """Construct a production NativeCostKernel with all data/code owners held."""
    context, bound = pack_points(sources, targets, lanes)
    if backend in ("numba", "numba_unrolled"):
        from .numba_kernel import euclidean_slice, make_unrolled
        callback = (make_unrolled(np.asarray(sources).shape[1])
                    if backend == "numba_unrolled" else euclidean_slice)
        return NativeCostKernel.from_numba(callback, max_cost=bound,
                                          user_data=context)
    if backend == "cython":
        import euclidean_cython
        return NativeCostKernel.from_cython(euclidean_cython, "euclidean_slice",
                                           max_cost=bound, user_data=context)
    if backend not in ("c", "cpp"):
        raise ValueError("backend must be c, cpp, cython, numba, or numba_unrolled")
    library = ctypes.CDLL(str(shared_library_path(library_dir, "euclidean_" + backend)))
    return NativeCostKernel.from_ctypes(library.euclidean_slice, max_cost=bound,
                                       user_data=context, owners=(library,))
