# Simulated Bifurcation for Combinatorial Optimization

Rust+Python implementation of the Simulated Bifurcation algorithm (BSB/DSB) for
MaxCut and portfolio optimization (QUBO). Competes with Toshiba SBM (FPGA) and
Fujitsu Digital Annealer on the standard Gset benchmark suite.

## Results

Sample from the full 69-instance Gset benchmark (DSB, 10s timeout, 6 P-cores):

| Instance | N | Result | Target | Diff | Time | vs Toshiba SBM |
|----------|------:|-------:|-------:|-----:|-----:|:--------------:|
| G1 | 800 | 11624 | 11624 | 0 | 0.09s | tie |
| G14 | 800 | 3062 | 3064 | 2 | 9.67s | -1 |
| G15 | 800 | 3050 | 3050 | 0 | 0.73s | tie |
| G22 | 2000 | 13358 | 13359 | 1 | 9.60s | -1 |
| G49 | 3000 | 6000 | 6000 | 0 | 0.09s | tie |
| G50 | 3000 | 5880 | 5880 | 0 | 0.10s | tie |
| G55 | 5000 | 10288 | 10299 | 11 | 6.66s | -1 |
| G70 | 10000 | 9551 | 9591 | 40 | 9.62s | **+29** |
| G81 | 20000 | 13942 | 14060 | 118 | 6.51s | n/a |

Toshiba SBM runs on dedicated FPGA hardware with 10s timeout. Our solver runs
on Apple Silicon (M-series CPU, software only) with the same 10s budget.

On the largest instances (N=10000+), we **outperform Toshiba SBM** thanks to
sparse CSR matrix operations that avoid O(N^2) memory bottlenecks.

## Key features

- **Rust core** with PyO3 bindings — no Python overhead in the hot loop
- **BSB and DSB** variants (Ballistic / Discrete Simulated Bifurcation)
- **Sparse CSR + SELL-C** matrix formats with NEON SIMD kernels
- **Heterogeneous per-core strategies** — each core explores different dt/n_iter,
  converges via shared best-energy feedback
- **1-opt + 2-opt local search** post-processing
- **P-core pinning** — macOS QoS-based thread affinity for performance cores
- **Rayon parallelism** — independent seeds across P-cores
- **Portfolio optimization** — QUBO formulation with day/tick separation,
  penalty scaling, and brute-force verification

## Installation

```bash
uv sync
make dev   # builds Rust extension via maturin develop --release
```

Requires Rust toolchain (`rustup`) and Python 3.9+.

## Notebooks

- **[gset_benchmark.ipynb](notebooks/gset_benchmark.ipynb)** — Full MaxCut benchmark on 69 Gset instances, comparison tables against Toshiba SBM and Fujitsu Digital Annealer
- **[portfolio.ipynb](notebooks/portfolio.ipynb)** — Portfolio stock selection via QUBO: brute-force verification, solver comparison, penalty scaling analysis
- **[portfolio_rust.ipynb](notebooks/portfolio_rust.ipynb)** — Rust solver tiers on portfolio QUBO: dense parallel, sparse + local search, heterogeneous adaptive, large-instance scaling

## Project structure

```
src_rust/
  lib.rs             PyO3 bindings, P-core thread pool, heterogeneous solver
  sb_solver.rs       SB core: Float trait, solve loop, NEON update kernels,
                     local search (1-opt + 2-opt), Ising energy evaluation
  sparse.rs          CSR matrix, SELL-C matrix, SpMV kernels (scalar + NEON),
                     fused sign-SpMV for DSB, bitmask SpMV
  accelerate.rs      Dense matvec via Apple Accelerate (sgemv, sgemm, SIMD)
  simd_ops.rs        SIMD sum and dot product (NEON aarch64, AVX2 x86_64)
  bin/bench_hwc.rs   Hardware benchmark for dense matvec kernels

src_python/bifurcation_algos/
  simulated_bifurcation.py   Gset I/O, MaxCut utilities, benchmark runner
  reference.py               Pure-Python BSB/DSB reference implementations
  portfolio.py               QUBO formulation for portfolio optimization
  benchmark_reference.py     Toshiba SBM & arxiv reference data, plotting
  generate_benchmarks.py     CLI to generate portfolio benchmark instances
  sweep_portfolio.py         Parameter sweep for portfolio QUBO

notebooks/
  gset_benchmark.ipynb       MaxCut benchmark + comparison
  portfolio.ipynb            Portfolio optimization demo (Python reference)
  portfolio_rust.ipynb       Rust solver tiers on portfolio QUBO

Gset_num/                    Gset MaxCut benchmark graphs (72 instances)
benchmarks/                  Portfolio benchmark instances
tests/                       Test suite
```

## References

- Goto et al. "Combinatorial optimization by simulating adiabatic bifurcations
  in nonlinear Hamiltonian systems" (Science Advances, 2019)
- Tatsumura et al. "Real-time Trading System based on Selections of Potentially
  Profitable, Uncorrelated, and Balanced Stocks by NP-hard Combinatorial
  Optimization" (2023) — portfolio QUBO formulation
- Toshiba SBM FPGA results ([Medium article](https://medium.com/toshiba-sbm/benchmarking-the-max-cut-problem-on-the-simulated-bifurcation-machine-e26e1127c0b0))
- arXiv 2507.22117 — Digital Annealer / QIS3 comparison on Gset
- arXiv 2510.21105 — G63 best-known record (27,047)
