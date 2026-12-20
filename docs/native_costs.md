# Native batched cost functions

`NativeCostKernel` lets Python users supply a compiled C ABI function from C,
C++, Cython, or Numba. It uses the existing lazy solver: costs are computed into
solver-owned buffers instead of materializing an `n1 × n2` matrix. There is no
Python call on the cost evaluation path and no dependency on Numba or Cython
unless that adapter/example is used.

## ABI and batching

The public, C-compatible header is `fastest_ot/cost_callback.h`. Find its include
directory with `fastest_ot.get_include()` (also available in an installed wheel).

```c
void cost_slice(uint64_t source, uint64_t target_begin, uint64_t count,
                double *out, void *user_data);
```

Fill `out[k] = cost(source, target_begin + k)` for `0 <= k < count`.
Indices are zero based, with source and target indices in their own collections.
No call crosses a source row. The length can vary: initialization requests whole
rows; pricing requests smaller slices; tree operations and objective evaluation
request single entries. Output memory belongs to the solver and must not be
retained. A scalar callback is not required. Do not assume particular block sizes,
call order, alignment beyond `double`, or that an arc is evaluated only once.

The solver supplies parallelism. A callback can execute concurrently on several
native threads and must not access Python objects, acquire the GIL, or propagate
C++/Python exceptions through its C ABI. Use private scratch storage or explicitly
thread-safe state; fill the supplied output directly. Avoid nested parallelism
inside the kernel. This minimal `void` ABI does not provide recoverable callback
error reporting: validate data and prepare buffers before solving.

## Cost range and upper bound

Return finite, nonnegative costs. For example, raw edit distances of 2 or 100
are valid. Provide `max_cost` as a finite, nonnegative upper bound when you can
compute it cheaply. A bound of zero is valid when every cost is zero.
An understated bound violates the callback contract.

When you omit `max_cost`, the adapter warns that solver construction must
evaluate all source–target pairs to find the maximum. This adds an O(n1 × n2)
pass before pricing. The solver caches the result for that instance.

## Python API and ownership

```python
kernel = NativeCostKernel.from_numba(
    compiled_callback, max_cost=bound,
    user_data=context, owners=(other_data,),
)
solver = DenseNetworkSimplex(supplies, negative_demands, kernel=kernel)
status = solver.run()
```

The alternative constructors are:

```python
NativeCostKernel.from_cython(module, "function_name", max_cost=bound,
                             user_data=context, owners=())
NativeCostKernel.from_ctypes(library.function, max_cost=bound,
                            user_data=context, owners=(library,))
NativeCostKernel.from_address(address, max_cost=bound,
                             user_data=context, owners=(code_owner, data_owner))
```

`user_data` can be an integer address, `ctypes.c_void_p`, a ctypes structure or
pointer, a NumPy array (its data address is used), or `None`. The callback defines
its own native data layout; fastestOT imposes no coordinate or string encoding.
The adapters retain their compiled function/module and `user_data` object, plus
all explicit `owners`. The solver retains the kernel and its input arrays. Include
all independently allocated backing arrays and shared libraries in `owners` when
necessary. An integer address alone does not retain an allocation. Keep the cost
definition, context, and referenced arrays unchanged for the solver's lifetime,
including between resumed `run()` calls and later `objective_value()` calls.

Numba requires `@cfunc` with this exact signature:

```python
from numba import cfunc, types
signature = types.void(types.uint64, types.uint64, types.uint64,
                       types.CPointer(types.float64), types.voidptr)

@cfunc(signature)
def callback(source, target_begin, count, out, user_data):
    # Native-only loop; fill all count outputs.
    ...
```

`from_numba` checks the exported C signature. `from_cython` extracts the named
`__pyx_capi__` capsule and checks its signature; declare the entry point as:

```cython
from libc.stdint cimport uint64_t
cdef api void callback(uint64_t source, uint64_t target_begin, uint64_t count,
                       double* out, void* user_data) noexcept nogil:
    ...
```

`from_ctypes` declares the expected argument/return types for a loaded native
symbol; C/C++ users must match the ABI (C++ exports should use `extern "C"`).
It is not an adapter for Python functions wrapped in `ctypes.CFUNCTYPE`.
`from_address` is the low-level escape hatch; addresses have no signature metadata.

Construction, `run()`, and objective evaluation release the GIL around native
work. Concurrent operations on the same solver raise `RuntimeError`; independent
solvers can execute concurrently.

Solver profiling is off by default. Configure with
`-DFASTEST_OT_ENABLE_PROFILING=ON` to collect and print phase timings. Run
one solve at a time for per-solve measurements because the counters aggregate
across the process.

## Examples

The [Levenshtein examples](../examples/native_costs/README.md#levenshtein) compare one-dimensional
`uint8` arrays. The demo converts readable ASCII text into those arrays before
passing them to C, Cython, or Numba. The
[Euclidean examples](../examples/native_costs/README.md#euclidean) work on coordinates.

See the [design note](../designs/native-cost-kernels.md) for what we measured
and where fixed-dimension specialization can help.
