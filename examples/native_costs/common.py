"""Pack uint8 sequences for the Levenshtein callbacks."""

import sys
from pathlib import Path

import numpy as np

MAX_LENGTH = 256


def ascii_bytes(text):
    """Turn readable demo input into the byte array consumed by the kernel."""
    return np.frombuffer(text.encode("ascii"), dtype=np.uint8)


def pack_sequences(sources, targets, normalized=True):
    """Pack a uint32 header and offsets, followed by concatenated uint8 data."""
    if len(sources) == 0 or len(targets) == 0:
        raise ValueError("both sequence collections must be nonempty")

    sequences = [np.asarray(sequence) for sequence in (*sources, *targets)]
    if any(sequence.ndim != 1 or sequence.dtype != np.uint8
           for sequence in sequences):
        raise TypeError("inputs must be one-dimensional uint8 arrays")
    max_length = max(sequence.size for sequence in sequences)
    if max_length > MAX_LENGTH:
        raise ValueError("example kernels support at most 256 bytes per sequence")

    offsets = [0]
    for sequence in sequences:
        offsets.append(offsets[-1] + sequence.size)
    prefix_words = 5 + len(offsets)
    prefix_bytes = prefix_words * np.dtype(np.uint32).itemsize
    total_bytes = prefix_bytes + offsets[-1]
    if total_bytes >= 2**32:
        raise ValueError("example context exceeds its uint32 offset range")

    context = np.empty(total_bytes, dtype=np.uint8)
    context[:prefix_bytes].view(np.uint32)[:] = [
        len(sources), len(sequences), int(normalized), total_bytes, max_length,
        *offsets,
    ]
    context[prefix_bytes:] = np.concatenate(sequences)
    context.flags.writeable = False
    return context, 1.0 if normalized else float(max_length)


def demonstrate(make_kernel):
    from fastest_ot import DenseNetworkSimplex

    source_sequences = [ascii_bytes(text) for text in ("kitten", "sitting", "")]
    target_sequences = [ascii_bytes(text) for text in ("sitten", "kitten", "")]
    n, m = len(source_sequences), len(target_sequences)
    supplies = np.full(n, 1.0 / n)
    demands = np.full(m, -1.0 / m)

    for normalized in (False, True):
        kernel = make_kernel(source_sequences, target_sequences, normalized=normalized)
        solver = DenseNetworkSimplex(supplies, demands, kernel=kernel)
        assert solver.run() == 1

        rows, cols, values, shape = solver.flow_matrix()
        flow = np.zeros(shape)
        flow[rows, cols] = values
        print("normalized" if normalized else "raw", "edit distance")
        print("objective:", solver.objective_value())
        print("transport:\n", flow)


def shared_library_path(directory, name):
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    return Path(directory).resolve() / (name + suffix)
