"""Run from this directory: python setup_cython.py build_ext --inplace."""
from pathlib import Path
from setuptools import Extension, setup
from Cython.Build import cythonize
from fastest_ot import get_include

HERE = Path(__file__).resolve().parent
setup(
    name="fastestot-levenshtein-example",
    ext_modules=cythonize([
        Extension("levenshtein_cython", [str(HERE / "levenshtein_cython.pyx")],
                  include_dirs=[str(HERE), get_include()]),
    ], language_level=3),
)
