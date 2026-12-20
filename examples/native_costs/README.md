# Native cost examples

## Levenshtein

The Levenshtein demos compare byte arrays. They use ASCII to make the inputs
readable in Python. From an environment with fastestOT installed, run
`python examples/native_costs/levenshtein_numba.py` for the Numba version.

Build the C callback and run its demo from the repository root:

```sh
cmake -S . -B build -DFASTEST_OT_BUILD_NATIVE_EXAMPLES=ON
cmake --build build --target levenshtein
python examples/native_costs/levenshtein_c.py build
```

With a multi-config generator, pass the directory containing the library, for
example `build/Release`.

For Cython, run `python setup_cython.py build_ext --inplace` from this directory,
then run `python levenshtein_cython_example.py`.

## Euclidean

The Euclidean C, C++, Cython, and Numba examples are in [euclidean](euclidean).
Configure with `-DFASTEST_OT_BUILD_EUCLIDEAN_TESTS=ON` to build the callback
libraries and their test bridge.

The optional native callback integration tests are validated on Linux. Their
harness uses Unix shared-library flags and POSIX timing.
