"""Run all benchmarks: `uv run python -m bench`"""

from bifurcation_algos import _core
from bench import numpy_vs_rust

# Rust microbench (simd vs naive vs cache latency)
_core.run_microbench()

# Python: numpy vs rust via pyo3
print("numpy vs rust — array sum")
numpy_vs_rust.run()
print()
