"""Adapters for the native row-slice cost ABI (no Python calls during solving)."""

import ctypes
import importlib
import operator
import warnings

from _fastest_ot import _NativeCostKernel

_ARGUMENTS = (
    ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_double), ctypes.c_void_p,
)


def _context_address(context):
    if context is None:
        return 0
    if hasattr(context, "ctypes") and hasattr(context.ctypes, "data"):
        return context.ctypes.data
    if isinstance(context, ctypes.Structure):
        return ctypes.addressof(context)
    if isinstance(context, ctypes.c_void_p):
        return context.value or 0
    try:
        return operator.index(context)
    except TypeError:
        return ctypes.cast(context, ctypes.c_void_p).value or 0


class NativeCostKernel(_NativeCostKernel):
    """Native callback with an optional nonnegative cost bound and lifetime owners.

    ABI: void(uint64_t source, uint64_t target_begin, uint64_t count,
              double *out, void *user_data).

    Fill every output entry with a finite nonnegative cost within max_cost if supplied. Calls can be
    concurrent, out of order, and length one or a whole row. No Python access,
    exceptions, or retained output pointers are permitted inside the callback.
    The context and its data must stay valid and unchanged for the solver's
    lifetime. All explicitly supplied owners are retained, as is user_data
    itself. An integer pointer alone does not own its backing allocation.
    """

    def __init__(self, address, *, max_cost=None, user_data=None, owners=()):
        if max_cost is None:
            warnings.warn(
                "No max_cost supplied. Solver construction scans all arc costs to find the maximum.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            max_cost = float(max_cost)
        super().__init__(operator.index(address), max_cost,
                         _context_address(user_data), (user_data, tuple(owners)))

    @classmethod
    def from_address(cls, address, *, max_cost=None, user_data=None, owners=()):
        """Wrap an expert-supplied C ABI address; its signature is not checkable."""
        return cls(address, max_cost=max_cost, user_data=user_data, owners=owners)

    @classmethod
    def from_numba(cls, callback, *, max_cost=None, user_data=None, owners=()):
        """Wrap a Numba @cfunc, checking its C signature and retaining its code."""
        function = callback.ctypes
        if function.restype is not None or tuple(function.argtypes) != _ARGUMENTS:
            raise TypeError("Numba callback must use the fastestOT row-slice ABI")
        return cls(callback.address, max_cost=max_cost, user_data=user_data,
                   owners=(callback, function, *owners))

    @classmethod
    def from_ctypes(cls, function, *, max_cost=None, user_data=None, owners=()):
        """Wrap a symbol from ctypes.CDLL; declares the expected C ABI.

        Supply the library in owners. This is for native symbols, not Python
        functions wrapped with ctypes.CFUNCTYPE (which reacquire the GIL).
        """
        function.argtypes = list(_ARGUMENTS)
        function.restype = None
        address = ctypes.cast(function, ctypes.c_void_p).value
        return cls(address, max_cost=max_cost, user_data=user_data,
                   owners=(function, *owners))

    @classmethod
    def from_cython(cls, module, name, *, max_cost=None, user_data=None, owners=()):
        """Wrap a cdef api void callback declared noexcept nogil.

        Its three indices must be declared using libc.stdint.uint64_t.
        No Numba dependency is needed to extract the Cython API capsule.
        """
        if isinstance(module, str):
            module = importlib.import_module(module)
        capsule = module.__pyx_capi__[name]
        get_name = ctypes.pythonapi.PyCapsule_GetName
        get_name.argtypes = [ctypes.py_object]
        get_name.restype = ctypes.c_char_p
        signature = get_name(capsule)
        expected = b"void(uint64_t,uint64_t,uint64_t,double*,void*)"
        if signature is None or b"".join(signature.split()) != expected:
            raise TypeError("Cython callback must use the fastestOT row-slice ABI")
        get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
        get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
        get_pointer.restype = ctypes.c_void_p
        address = get_pointer(capsule, signature)
        return cls(address, max_cost=max_cost, user_data=user_data,
                   owners=(module, capsule, *owners))
