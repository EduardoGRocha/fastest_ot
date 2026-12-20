"""Compile an entire row-slice callback to the C ABI with Numba @cfunc."""
import numpy as np
from numba import carray, cfunc, types
from fastest_ot import NativeCostKernel
from common import demonstrate, pack_sequences

SIGNATURE = types.void(
    types.uint64, types.uint64, types.uint64,
    types.CPointer(types.float64), types.voidptr,
)


@cfunc(SIGNATURE)
def levenshtein_slice(source, target_begin, count, out, context):
    header = carray(context, (5,), dtype=np.uint32)
    prefix_words = 5 + int(header[1]) + 1
    metadata = carray(context, (prefix_words,), dtype=np.uint32)
    data = carray(context, (int(header[3]),), dtype=np.uint8)
    bytes_begin = 4 * prefix_words
    a_start = bytes_begin + int(metadata[5 + source])
    na = int(metadata[5 + source + 1]) - int(metadata[5 + source])
    # One private scratch allocation per batched call, reused for every target.
    work = np.empty(257, dtype=np.uint32)
    for k in range(count):
        target = int(header[0]) + target_begin + k
        b_start = bytes_begin + int(metadata[5 + target])
        nb = int(metadata[5 + target + 1]) - int(metadata[5 + target])
        for j in range(nb + 1):
            work[j] = j
        for i in range(1, na + 1):
            diagonal = work[0]
            work[0] = i
            for j in range(1, nb + 1):
                above = work[j]
                substitution = diagonal + (data[a_start + i - 1] != data[b_start + j - 1])
                work[j] = min(above + 1, work[j - 1] + 1, substitution)
                diagonal = above
        length = max(na, nb)
        out[k] = work[nb] / length if header[2] and length else work[nb]


def make_kernel(sources, targets, normalized=True):
    context, bound = pack_sequences(sources, targets, normalized)
    return NativeCostKernel.from_numba(
        levenshtein_slice, max_cost=bound, user_data=context,
    )


if __name__ == "__main__":
    demonstrate(make_kernel)
