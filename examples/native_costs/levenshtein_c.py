"""Load the C callback from a compiled shared library."""
import ctypes
import sys
from fastest_ot import NativeCostKernel
from common import demonstrate, pack_sequences, shared_library_path


def make_kernel(sources, targets, normalized=True, library_dir="build"):
    context, bound = pack_sequences(sources, targets, normalized)
    library = ctypes.CDLL(str(shared_library_path(library_dir, "levenshtein")))
    return NativeCostKernel.from_ctypes(
        library.levenshtein_slice, max_cost=bound,
        user_data=context, owners=(library,),
    )


if __name__ == "__main__":
    library_dir = sys.argv[1] if len(sys.argv) > 1 else "build"
    demonstrate(lambda sources, targets, normalized: make_kernel(
        sources, targets, normalized, library_dir))
