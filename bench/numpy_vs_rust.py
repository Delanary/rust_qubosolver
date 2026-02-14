"""Benchmark numpy.sum vs Rust SIMD array_sum at cache hierarchy levels."""

import numpy as np
from bifurcation_algos import _core
from bench import LEVELS, measure, print_group


def run():
    rows_rust = []
    rows_numpy = []
    for tag, n in LEVELS:
        a = np.arange(n, dtype=np.float64)
        rows_rust.append((tag, n * 8, n, measure(_core.array_sum, a)))
        rows_numpy.append((tag, n * 8, n, measure(np.sum, a)))

    print_group("rust simd_sum (via pyo3)", rows_rust)
    print_group("numpy.sum", rows_numpy)
