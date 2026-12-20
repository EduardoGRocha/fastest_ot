"""Use a Cython cdef api function without a Python callback trampoline."""
import levenshtein_cython
from fastest_ot import NativeCostKernel
from common import demonstrate, pack_sequences


def make_kernel(sources, targets, normalized=True):
    context, bound = pack_sequences(sources, targets, normalized)
    return NativeCostKernel.from_cython(
        levenshtein_cython, "levenshtein_slice", max_cost=bound, user_data=context,
    )


if __name__ == "__main__":
    demonstrate(make_kernel)
