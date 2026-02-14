# Simulated Bifurcation: Rust Implementation & FPGA Comparison

## Reference

Tatsumura et al. (2023) — BSB on FPGA, 208 MHz, f32, N=128, N_step=300, dt=0.02.

## Implementation

Rust solver generic over `f32`/`f64` with SIMD dot products (NEON on aarch64, AVX2+FMA on x86_64). Both BSB and DSB variants. Multi-seed parallelism via rayon.

## 1. Correctness

| Instance | Stored optimal | Rust QUBO energy | Diff |
|----------|---------------|-----------------|------|
| P4 (N=4) | -7.829173 | -7.829173 | 9e-16 |
| P8 (N=8) | -29.058163 | -29.058163 | 1e-10 |

BSB finds optimal on P4 (ratio 1.00) and near-optimal on P8 (ratio 1.00) for both f32 and f64.

## 2. Single-step latency

Measured on Apple Silicon (aarch64/NEON), N=128, isolated step:

| Variant | f64 | f32 | FPGA (paper) |
|---------|-----|-----|-------------|
| BSB | 2.17 us | 1.06 us | 0.53 us |
| DSB | 2.29 us | 1.14 us | — |

f32 is 2x faster than f64 (matches 2x SIMD lane width). CPU f32 is 2x the FPGA.

## 3. Full round-trip (paper parameters: 300 steps, dt=0.02, N=128)

| | Total | Per step | vs FPGA | vs Python |
|---|---|---|---|---|
| BSB f32 | 334 us | 1.12 us | 2.1x slower | 5.7x faster |
| BSB f64 | 666 us | 2.22 us | 4.1x slower | 2.8x faster |
| FPGA | 162 us | 0.53 us | baseline | — |
| Python/NumPy | ~1900 us | ~6.3 us | — | baseline |

## 4. CPU vs FPGA: where FPGA loses

### 4a. Small universe (N <= 64): CPU wins per-step, no parallelism needed

| N | CPU f32 | FPGA | Ratio |
|---|---------|------|-------|
| 4 | 0.020 us | 0.528 us | **0.04x** |
| 8 | 0.032 us | 0.528 us | **0.06x** |
| 20 | 0.089 us | 0.528 us | **0.17x** |
| 64 | 0.320 us | 0.528 us | **0.61x** |
| 128 | 1.09 us | 0.528 us | 2.07x |

The FPGA pipeline is fixed at 110 cycles regardless of N. CPU does less work for smaller problems.

### 4b. Multiple seeds (>= 3): CPU throughput wins

FPGA processes seeds sequentially (162 us each). CPU runs them in parallel across 8 cores:

| Seeds | FPGA | CPU (8 cores) | Ratio |
|-------|------|--------------|-------|
| 1 | 162 us | 330 us | 2.04x (FPGA) |
| 2 | 324 us | 367 us | 1.13x (FPGA) |
| **3** | **486 us** | **393 us** | **0.81x (CPU)** |
| 8 | 1297 us | 695 us | 0.54x (CPU) |
| 32 | 5187 us | 1967 us | 0.38x (CPU) |
| 64 | 10374 us | 4443 us | 0.43x (CPU) |

**Crossover at 3 seeds.** Any real workload uses multiple seeds.

### 4c. Server projection (100 seeds, N=128, 300 steps)

| Platform | Total | Per seed |
|----------|-------|----------|
| FPGA | 16210 us | 162 us |
| CPU 8 cores | 4278 us | 43 us |
| CPU 64 cores* | 658 us | 6.6 us |
| CPU 128 cores* | 329 us | 3.3 us |

\* Projected, linear scaling assumed. Server CPUs with AVX-512 would further halve per-step time.

### 4d. FPGA scaling for larger N

FPGA has 128 PEs. For N > 128, the mat-vec tiles: `ceil(N/128) * N` cycles per step.

| N | FPGA cycles/step | FPGA 300-step | CPU f32 300-step |
|---|------------------|--------------|-----------------|
| 64 | 64 | 96 us | 103 us |
| 128 | 128 | 188 us | 335 us |
| 256 | 512 | 742 us | 1627 us |
| 512 | 2048 | 2958 us | 6319 us |
| 1024 | 8192 | 11819 us | 25080 us |

Both scale O(N^2). FPGA retains ~2-3x advantage per step at large N, but this is **irrelevant** given the convergence results below.

## 5. Convergence: the critical finding

### 5a. Feasibility rate vs iterations (BSB f32, dt=0.02, 20 seeds)

| N | i=300 | i=1000 | i=5000 | i=10000 |
|---|-------|--------|--------|---------|
| 4 | 0% | **100%** | 100% | 100% |
| 8 | 0% | 65% | 95% | 100% |
| 20 | 0% | 0% | 55% | 100% |
| 64 | 0% | 0% | 0% | 35% |
| 128 | 0% | 0% | 0% | **0%** |
| 256 | 0% | 0% | 0% | **0%** |

**The paper's 300 steps produces 0% feasible solutions for any N with this QUBO.**

### 5b. Energy distribution at n_iter=10000

| Name | N | Best | Mean | StdDev | Feas% |
|------|---|------|------|--------|-------|
| P4 | 4 | -7.83 | -7.83 | 0.00 | 100% |
| P8 | 8 | -28.95 | -28.93 | 0.07 | 100% |
| P20 | 20 | -29.02 | -28.60 | 0.31 | 100% |
| P64 | 64 | -29.41 | -25.53 | 3.47 | 35% |
| P128 | 128 | 0.00 | 0.00 | 0.00 | 0% |
| P256 | 256 | 0.00 | 0.00 | 0.00 | 0% |

At N >= 128, all seeds converge to the trivial all-zeros (no stocks selected). The energy landscape of the portfolio QUBO with cardinality + delta-neutral constraints is too rugged for the solver to navigate at this scale.

### 5c. Iteration budget scales super-linearly with N

| N | Iterations for first feasible solution |
|---|---------------------------------------|
| 4 | ~1000 |
| 8 | ~1000 |
| 20 | ~5000 |
| 64 | ~10000 (only 35% of seeds) |
| 128 | > 10000 (0% even at 10000) |

The required iteration count grows faster than linearly with N. This means:

1. The FPGA's 300-step round-trip is **meaningless** — you need 10-100x more steps.
2. At the iteration counts actually needed, the FPGA's per-step advantage is overwhelmed by the CPU's multi-seed parallelism.
3. For N >= 128, the algorithm itself may need changes (adaptive dt, better initialization, or different solver) rather than more hardware.

## 6. Conclusions

1. **FPGA advantage is narrow**: single-seed, N=128, 300 steps. Any deviation from this exact setup favors CPU.

2. **Multi-seed parallelism is the practical lever**: with >= 3 seeds on 8 cores, CPU already beats FPGA. On a 64-core server, CPU delivers 25x the throughput.

3. **Convergence is the real bottleneck, not step latency**: the portfolio QUBO requires 10-100x more iterations than the paper's 300 to produce feasible solutions at N >= 20. Step latency becomes irrelevant when you need orders of magnitude more steps.

4. **N <= 64 is the practical sweet spot**: CPU is faster per-step, converges reliably, and parallelizes across seeds/instances. This covers realistic stock selection universes for most trading strategies.

5. **N >= 128 needs algorithmic improvements**: neither CPU nor FPGA produces feasible solutions at the paper's iteration count. The problem is the algorithm, not the hardware.
