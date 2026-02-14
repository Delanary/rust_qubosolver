# Simulated Bifurcation for Portfolio Optimization

Python/Rust implementation of the Simulated Bifurcation (SB) algorithm for
combinatorial optimization, with a QUBO formulation for portfolio stock selection
based on [Tatsumura et al. (2023)](https://arxiv.org/abs/2307.06339).

## Execution flow

### 1. Problem setup (one-time)

```
delta_p, sigma  -->  PortfolioQUBO  -->  J (NxN), h (Nx1)  -->  normalize  -->  BSB/DSB solver
   market data        QUBO build        Ising conversion       J/h scaling       SB dynamics
```

**`PortfolioQUBO`** constructs a QUBO matrix Q from three components, then converts
to Ising form (J coupling matrix + h bias vector):

| Component | Formula | Purpose |
|---|---|---|
| Q_cost | diag: `-c1*\|dp_i\|`, off-diag: `sigma_{i,j}` | Maximize returns, minimize correlations |
| Q_card | `c2 * (sum(b) - Ns)^2` expanded | Select exactly Ns stocks |
| Q_delta | `c3 * (sum(sgn(dp)*b))^2` expanded | Balance longs and shorts |

The QUBO decomposes into **day components** (from sigma, recomputed daily) and
**tick components** (from delta_p, recomputed per price tick). On a tick update,
only the O(N) tick part is rebuilt instead of the full O(N^2) matrix.

### 2. Normalization

The portfolio QUBO produces a bias vector h that is much larger than J (due to
cardinality penalty terms scaling as c2*N). Without normalization, h dwarfs the
coupling and all spins collapse to the same state.

```python
scale = max(|J|_max, |h|_max)
J_norm, h_norm = J / scale, h / scale
```

This preserves the ground state while keeping the SB dynamics well-conditioned.
The xi parameter is computed from J alone: `xi = 0.5 * sqrt(N-1) / ||J||_F`.

### 3. BSB inner loop (hot path)

The Ballistic SB update per step:

```
y  +=  dt * [ -(delta - p(t)) * x  +  xi * (J @ x - h) ]     # momentum
x  +=  dt * delta * y                                          # position
clip |x_i| > 1:  x_i = sign(x_i),  y_i = 0                   # saturation
```

This runs for `n_iter` steps (300 in the paper, 5000 in our defaults).

## Performance profile (N=128, one BSB step)

Total: **~6.4 us/step** on Apple M-series CPU (Python/NumPy).

```
  Operation                                     Time     %    Notes
  ─────────────────────────────────────────────────────────────────────
  J @ x  (BLAS dgemv, 128x128 * 128x1)        1.88 us  29%  Irreducible. Actual compute.
  Jx -= h                                      0.26 us   4%  NumPy dispatch overhead >> work
  Jx *= dt_xi                                  0.36 us   6%  NumPy dispatch overhead >> work
  (dt*(delta-p[t])) * x                        0.51 us   8%  Scalar * array, allocates temp
  Jx -= pump_term                              0.26 us   4%  NumPy dispatch overhead >> work
  y += Jx                                      0.28 us   4%  NumPy dispatch overhead >> work
  x += dt_delta * y                            0.64 us  10%  Scalar * array + in-place add
  np.abs(x) > 1.0                              0.68 us  11%  abs + comparison, allocates mask
  mask.any() + conditional clip                0.66 us  10%  Branch check + fancy indexing
  Python loop + method dispatch                0.18 us   3%  Negligible
  ─────────────────────────────────────────────────────────────────────
  Unaccounted (cache effects, measurement)     0.69 us  11%
```

### Where the overhead is

For N=128, the arrays are **1 KB** (128 * 8 bytes). At this size, the actual
SIMD arithmetic takes nanoseconds, but **each NumPy call costs ~0.3 us of
fixed overhead** (Python-to-C dispatch, dtype checking, output allocation).
With ~11 NumPy calls per step, that is **~3.3 us of call overhead vs ~1.9 us
of actual math**.

```
  NumPy dispatch overhead:  ~3.3 us  (52%)   <-- dominant cost
  BLAS matmul (actual):     ~1.9 us  (29%)   <-- irreducible compute
  Mask/clip logic:          ~1.3 us  (20%)   <-- abs, comparison, fancy indexing
```

### Optimizations applied

| Optimization | Before | After | Speedup |
|---|---|---|---|
| Sparse to dense J (auto-detect) | 15.1 us/step (csr_matrix.dot) | 1.9 us/step (BLAS @) | 8x |
| Fused in-place ops (no temporaries) | 22.3 us/step total | 6.3 us/step total | 3.5x |
| Mask-based clip vs np.where | 2.4 us (2x np.where) | 1.3 us (mask + assign) | 1.8x |

### Comparison with paper's FPGA

| | FPGA (Tatsumura 2023) | Python (this repo) | Ratio |
|---|---|---|---|
| Per-step time | 0.53 us | 6.3 us | 12x |
| 300-step run | 162 us | 2.2 ms | 14x |
| Clock | 208 MHz, 110 cycles/step | ~GHz, but 11 Python-to-C calls | |
| Precision | 32-bit float | 64-bit float | |

The remaining 12x gap per step is the cost of Python/NumPy dispatch overhead
on small arrays. Eliminating it requires moving the inner loop to a compiled
language (Rust via PyO3, or C via Cython/numba) to collapse the 11 per-step
Python-to-C transitions into a single function call.

## Project structure

```
src_python/bifurcation_algos/
  simulated_bifurcation.py   # BSB/DSB solvers, Gset utilities
  portfolio.py               # QUBO formulation, file I/O, brute-force solver
  run_portfolio.py           # CLI entrypoint for portfolio experiments
  generate_benchmarks.py     # Generates fixed benchmark instances

benchmarks/portfolio/
  P4.txt, P8.txt, ...       # Fixed benchmark instances (Gset-style text)
  P4_sol.txt, P8_sol.txt    # Brute-force optimal solutions for small N

Gset_num/                    # Max-Cut benchmark graphs

tests/
  test_portfolio.py          # 29 tests: QUBO, Ising, solver, benchmarks
```

## Usage

```bash
# Install dependencies
uv sync

# Run portfolio optimization on synthetic data
uv run python -m bifurcation_algos.run_portfolio

# Generate benchmark data
uv run python -m bifurcation_algos.generate_benchmarks

# Run tests
uv run pytest tests/test_portfolio.py -v
```

## Benchmark data format

Portfolio instances use a Gset-style text format:

```
N  Ns  M              # N stocks, Ns to select, M sigma entries
c1  c2  c3            # penalty weights
1  delta_p_1          # 1-indexed stock deviations
2  delta_p_2
...
i  j  sigma_ij        # 1-indexed upper triangle of correlation matrix
...
```
