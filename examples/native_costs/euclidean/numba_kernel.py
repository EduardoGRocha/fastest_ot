"""Allocation-free native Euclidean callback, with explicit IEEE FMA operations."""
import math
from functools import lru_cache
import operator
import numpy as np
from llvmlite import ir
from numba import carray, cfunc, types
from numba.extending import intrinsic


@intrinsic
def _fma(typing_context, x, y, z):
    # Use the same fused multiply-add operations as the C and Cython kernels, without
    # enabling reassociation, approximate square roots, or blanket fastmath.
    if (x, y, z) != (types.float64, types.float64, types.float64):
        return None
    signature = types.float64(x, y, z)
    def codegen(context, builder, sig, args):
        function = builder.module.declare_intrinsic(
            "llvm.fma", [ir.DoubleType()],
            ir.FunctionType(ir.DoubleType(), [ir.DoubleType()] * 3))
        return builder.call(function, args)
    return signature, codegen


@intrinsic
def _double_pointer(typing_context, pointer):
    # carray's Python-style negative-index wrapping can turn contiguous SIMD
    # loads into costly gathers. Raw pointer indexing has C semantics instead.
    signature = types.CPointer(types.float64)(pointer)
    def codegen(context, builder, sig, args):
        return builder.bitcast(args[0], context.get_value_type(sig.return_type))
    return signature, codegen


SIGNATURE = types.void(types.uint64, types.uint64, types.uint64,
                       types.CPointer(types.float64), types.voidptr)


@lru_cache(maxsize=32)
def make_unrolled(dimensions):
    """Compile a fixed-D callback with all dimension arithmetic straight-line.

    Only the target-range loop remains. The caller must pair this callback
    with a context packed for exactly this dimension count. Compilation is
    setup work, and the returned CFunc must be kept alive with its pointer.
    """
    dimensions = operator.index(dimensions)
    if dimensions < 1:
        raise ValueError("dimensions must be positive")
    # Generate explicit statements so neither Numba nor LLVM needs a heuristic
    # to unroll a runtime dimension loop. Coordinates stay in registers across
    # target points, and partial sums do not round-trip through the output.
    lines = ["def unrolled_slice(row, begin, count, out, context):",
             "    meta = carray(context, (8,), dtype=np.uint64)",
             "    src_stride = int(meta[0])",
             "    tgt_stride = int(meta[1])",
             "    data = _double_pointer(context)",
             "    src_idx = int(row)",
             "    tgt_idx = int(begin)",
             "    n = int(count)",
             f"    base = 8 + {dimensions} * src_stride + tgt_idx"]
    for d in range(dimensions):
        lines.append(f"    s{d} = data[8 + {d} * src_stride + src_idx]")
    lines.append("    for k in range(n):")
    for d in range(dimensions):
        lines.append(f"        dx{d} = s{d} - data[base + {d} * tgt_stride + k]")
        lines.append("        total = dx0 * dx0" if d == 0 else
                     f"        total = _fma(dx{d}, dx{d}, total)")
    lines.append("        out[k] = math.sqrt(total)")
    source = "\n".join(lines) + "\n"
    namespace = dict(globals())
    exec(compile(source, f"<euclidean_unrolled_{dimensions}d>", "exec"), namespace)
    callback = cfunc(SIGNATURE)(namespace["unrolled_slice"])
    callback.generated_source = source
    return callback


@cfunc(SIGNATURE)
def euclidean_slice(row, begin, count, out, context):
    meta = carray(context, (8,), dtype=np.uint64)
    src_stride = int(meta[0])
    tgt_stride = int(meta[1])
    dims = int(meta[2])
    data = _double_pointer(context)
    src_idx = int(row)
    tgt_idx = int(begin)
    n = int(count)
    base = 8 + dims * src_stride + tgt_idx
    sx = data[8 + src_idx]
    if n == 1:
        total = 0.0
        for d in range(dims):
            dx = data[8 + d * src_stride + src_idx] - data[base + d * tgt_stride]
            total = _fma(dx, dx, total)
        out[0] = math.sqrt(total)
        return
    if dims == 1:
        for k in range(n):
            out[k] = abs(sx - data[base + k])
    elif dims == 2:
        sy = data[8 + src_stride + src_idx]
        for k in range(n):
            dx = sx - data[base + k]
            dy = sy - data[base + tgt_stride + k]
            out[k] = math.sqrt(_fma(dx, dx, dy * dy))
    elif dims == 3:
        sy = data[8 + src_stride + src_idx]
        sz = data[8 + 2 * src_stride + src_idx]
        for k in range(n):
            dx = sx - data[base + k]
            dy = sy - data[base + tgt_stride + k]
            dz = sz - data[base + 2 * tgt_stride + k]
            out[k] = math.sqrt(_fma(dz, dz, _fma(dx, dx, dy * dy)))
    else:
        for k in range(n):
            dx = sx - data[base + k]
            out[k] = dx * dx
        for d in range(1, dims):
            value = data[8 + d * src_stride + src_idx]
            for k in range(n):
                dx = value - data[base + d * tgt_stride + k]
                out[k] = _fma(dx, dx, out[k])
        for k in range(n):
            out[k] = math.sqrt(out[k])
