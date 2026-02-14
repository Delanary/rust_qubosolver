#![allow(unused)]

#[path = "../bench.rs"]
mod bench;
#[path = "../simd_ops.rs"]
mod simd_ops;
#[path = "../portfolio.rs"]
mod portfolio;
#[path = "../sb_solver.rs"]
mod sb_solver;

use portfolio::{
    PortfolioInstance, PortfolioSolution, SolveConfig, PenaltyScaling, NormalizationMode,
};
use sb_solver::{Float, SBConfig, SBSolver, SBVariant, solve_multi_seed_parallel};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::path::Path;
use std::time::Instant;

const BENCH_DIR: &str = "benchmarks/portfolio";
const ALL_INSTANCES: &[&str] = &["P4", "P8", "P20", "P64", "P128", "P256", "P512", "P1024"];
const SCALED_INSTANCES: &[&str] = &["S16", "S32", "S64", "S128", "S256"];
const SCALED_DIR: &str = "benchmarks/portfolio_scaled";
const N_ITER: usize = 10000;
const DT: f64 = 0.05;
const SEED: u64 = 42;
const N_SEEDS: u64 = 10; // try multiple seeds, take best

fn main() {
    println!("sb_bench — Simulated Bifurcation (Rust) on portfolio benchmarks");
    print_arch();
    println!();

    // ── Part 0: h/J ratio diagnostics ─────────────────────────────
    println!("=== h/J Ratio Diagnostics ===");
    println!("  (Pre-normalization. High ratio = h dwarfs J = solver can't see couplings)");
    println!();
    println!("  {:>6} {:>4} {:>3} {:>10} {:>10} {:>8}",
             "Name", "N", "Ns", "h_max", "J_max", "h/J");
    println!("  {}", "─".repeat(48));

    for name in ALL_INSTANCES {
        let inst = PortfolioInstance::from_file(&Path::new(BENCH_DIR).join(format!("{name}.txt"))).unwrap();
        let ising = inst.to_ising();
        let j_max = ising.j.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let h_max = ising.h.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let ratio = h_max / j_max.max(1e-10);
        println!("  {:>6} {:>4} {:>3} {:>10.4} {:>10.4} {:>8.1}",
                 name, inst.n, inst.n_select, h_max, j_max, ratio);
    }

    println!();
    println!("  Scaled benchmarks (Ns=N/4, bounded h/J):");
    println!("  {:>6} {:>4} {:>3} {:>10} {:>10} {:>8}",
             "Name", "N", "Ns", "h_max", "J_max", "h/J");
    println!("  {}", "─".repeat(48));

    for name in SCALED_INSTANCES {
        let path = Path::new(SCALED_DIR).join(format!("{name}.txt"));
        if !path.exists() { continue; }
        let inst = PortfolioInstance::from_file(&path).unwrap();
        let ising = inst.to_ising();
        let j_max = ising.j.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let h_max = ising.h.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let ratio = h_max / j_max.max(1e-10);
        println!("  {:>6} {:>4} {:>3} {:>10.4} {:>10.4} {:>8.1}",
                 name, inst.n, inst.n_select, h_max, j_max, ratio);
    }

    // Show effect of linear penalty scaling on P-series
    println!();
    println!("  P-series with linear penalty scaling:");
    println!("  {:>6} {:>4} {:>3} {:>10} {:>10} {:>8} {:>8} {:>8}",
             "Name", "N", "Ns", "h_max", "J_max", "h/J", "c2_eff", "c3_eff");
    println!("  {}", "─".repeat(66));

    for name in ALL_INSTANCES {
        let inst = PortfolioInstance::from_file(&Path::new(BENCH_DIR).join(format!("{name}.txt"))).unwrap();
        let config = SolveConfig {
            penalty_scaling: PenaltyScaling::Linear,
            normalization: NormalizationMode::Joint,
            ..Default::default()
        };
        let (_ising, diag) = inst.to_ising_with_config(&config);
        println!("  {:>6} {:>4} {:>3} {:>10.4} {:>10.4} {:>8.1} {:>8.4} {:>8.4}",
                 name, inst.n, inst.n_select, diag.h_max, diag.j_max, diag.h_j_ratio,
                 diag.c2_eff, diag.c3_eff);
    }
    println!();

    // ── Part 1: Correctness verification ──────────────────────────
    println!("=== Correctness Verification ===");
    println!();
    for name in &["P4", "P8"] {
        verify_solution(name);
    }

    // ── Part 2: Solution quality (all instances) ──────────────────
    println!("=== Solution Quality ===");
    println!("  {:>6} {:>4} {:>12} {:>12} {:>12} {:>12} {:>6} {:>6}",
             "Name", "N", "BSB f64", "BSB f32", "DSB f64", "DSB f32", "N_sel", "Feas");
    println!("  {}", "─".repeat(82));

    for name in ALL_INSTANCES {
        report_quality(name);
    }
    println!();

    // ── Part 3: Paper comparison (N=128, 300 steps, dt=0.02) ──────
    println!("=== Paper Comparison: 300-step solve on N=128 (dt=0.02) ===");
    paper_comparison();

    // ── Part 4: Per-step microbenchmark (N=128) ───────────────────
    println!("=== Per-Step Microbenchmark (N=128, isolated step call) ===");
    println!();
    microbench_step();

    // ── Part 5: Full solve benchmarks ─────────────────────────────
    println!("=== Full Solve Benchmarks ({N_ITER} iters, dt={DT}) ===");
    full_solve_bench();

    // ── Part 6: CPU vs FPGA analysis ──────────────────────────────
    println!("╔══════════════════════════════════════════════════════════════╗");
    println!("║         CPU vs FPGA: Where does FPGA lose?                 ║");
    println!("╚══════════════════════════════════════════════════════════════╝");
    println!();
    cpu_vs_fpga_analysis();

    // ── Part 7: Convergence analysis ────────────────────────────
    println!("╔══════════════════════════════════════════════════════════════╗");
    println!("║     Convergence: Solution quality vs N and iterations       ║");
    println!("╚══════════════════════════════════════════════════════════════╝");
    println!();
    convergence_analysis();
}

// ── Correctness ────────────────────────────────────────────────────

fn verify_solution(name: &str) {
    let bench_dir = Path::new(BENCH_DIR);
    let inst = PortfolioInstance::from_file(&bench_dir.join(format!("{name}.txt"))).unwrap();
    let sol = PortfolioSolution::from_file(&bench_dir.join(format!("{name}_sol.txt"))).unwrap();

    // Verify QUBO energy matches stored value
    let computed_energy = inst.evaluate_qubo(&sol.binary);
    let energy_diff = (computed_energy - sol.energy).abs();
    let energy_ok = energy_diff < 1e-6;

    println!("  {name} (N={}): stored_energy={:.6}, computed={:.6}, diff={:.2e} {}",
             inst.n, sol.energy, computed_energy, energy_diff,
             if energy_ok { "OK" } else { "MISMATCH" });

    // Run BSB f64 and check solution quality
    let ising = inst.to_normalized_ising();
    let config = SBConfig { variant: SBVariant::BSB, n_iter: N_ITER, dt: DT, seed: SEED, ..Default::default() };
    let mut solver: SBSolver<f64> = SBSolver::new(&ising.j, &ising.h, ising.n, config);
    let result = solver.solve();
    let binary = portfolio::decode_spins_f64(&result.spins);
    let bsb_energy = inst.evaluate_qubo(&binary);
    let (card_ok, n_sel, delta_ok, delta_dev) = inst.check_feasibility(&binary);
    let ratio = if sol.energy != 0.0 { bsb_energy / sol.energy } else { f64::NAN };

    println!("    BSB f64: energy={:.6}, ratio_to_opt={:.2}, n_sel={}, card_ok={}, delta_ok={}",
             bsb_energy, ratio, n_sel, card_ok, delta_ok);

    // Run BSB f32
    let config32 = SBConfig { variant: SBVariant::BSB, n_iter: N_ITER, dt: DT, seed: SEED, ..Default::default() };
    let mut solver32: SBSolver<f32> = SBSolver::new(&ising.j, &ising.h, ising.n, config32);
    let result32 = solver32.solve();
    let binary32 = portfolio::decode_spins_f32(&result32.spins);
    let bsb32_energy = inst.evaluate_qubo(&binary32);
    let (card_ok32, n_sel32, delta_ok32, _) = inst.check_feasibility(&binary32);
    let ratio32 = if sol.energy != 0.0 { bsb32_energy / sol.energy } else { f64::NAN };

    println!("    BSB f32: energy={:.6}, ratio_to_opt={:.2}, n_sel={}, card_ok={}, delta_ok={}",
             bsb32_energy, ratio32, n_sel32, card_ok32, delta_ok32);
    println!();
}

// ── Quality report ─────────────────────────────────────────────────

fn report_quality(name: &str) {
    let bench_dir = Path::new(BENCH_DIR);
    let inst = PortfolioInstance::from_file(&bench_dir.join(format!("{name}.txt"))).unwrap();
    let ising = inst.to_normalized_ising();

    let mut energies = [f64::INFINITY; 4]; // BSB f64, BSB f32, DSB f64, DSB f32
    let mut best_n_sel = [0usize; 4];
    let mut best_feas = [false; 4];

    for (idx, (variant, is_f32)) in [
        (SBVariant::BSB, false), (SBVariant::BSB, true),
        (SBVariant::DSB, false), (SBVariant::DSB, true),
    ].iter().enumerate() {
        // Try multiple seeds, keep best energy
        for seed in 0..N_SEEDS {
            let config = SBConfig { variant: *variant, n_iter: N_ITER, dt: DT, seed, ..Default::default() };

            let (binary, energy) = if *is_f32 {
                let mut s: SBSolver<f32> = SBSolver::new(&ising.j, &ising.h, ising.n, config);
                let r = s.solve();
                let b = portfolio::decode_spins_f32(&r.spins);
                let e = inst.evaluate_qubo(&b);
                (b, e)
            } else {
                let mut s: SBSolver<f64> = SBSolver::new(&ising.j, &ising.h, ising.n, config);
                let r = s.solve();
                let b = portfolio::decode_spins_f64(&r.spins);
                let e = inst.evaluate_qubo(&b);
                (b, e)
            };

            if energy < energies[idx] {
                energies[idx] = energy;
                let (card_ok, n_sel, delta_ok, _) = inst.check_feasibility(&binary);
                best_n_sel[idx] = n_sel;
                best_feas[idx] = card_ok && delta_ok;
            }
        }
    }

    println!("  {:>6} {:>4} {:>12.4} {:>12.4} {:>12.4} {:>12.4} {:>6} {:>6}",
             name, inst.n,
             energies[0], energies[1], energies[2], energies[3],
             best_n_sel[0],
             if best_feas[0] { "yes" } else { "no" });
}

// ── Paper comparison: full 300-step solve, N=128 ───────────────────

fn paper_comparison() {
    let bench_dir = Path::new(BENCH_DIR);
    let inst = PortfolioInstance::from_file(&bench_dir.join("P128.txt")).unwrap();
    let ising = inst.to_normalized_ising();
    let n = inst.n;
    let n_steps = 300;    // paper: N_step = 300
    let paper_dt = 0.02;  // paper: dt = 0.02 (not 0.05!)

    println!("  Paper params: N={n}, N_step={n_steps}, dt={paper_dt}, BSB, f32");
    println!("  Paper (FPGA, 208 MHz): 162.1 us total (0.6 pre + 158.4 core + 3.1 post)");
    println!("  Python/NumPy (f64):    ~1.9 ms total, ~6.3 us/step");
    println!();

    // Measure full solve (construction + solve + extract spins)
    // This is the complete round-trip: what you'd call from application code.
    for (label, variant, is_f32) in [
        ("BSB f64", SBVariant::BSB, false),
        ("BSB f32", SBVariant::BSB, true),
        ("DSB f64", SBVariant::DSB, false),
        ("DSB f32", SBVariant::DSB, true),
    ] {
        // Warmup
        for _ in 0..5 {
            let config = SBConfig { variant, n_iter: n_steps, dt: paper_dt, seed: SEED, ..Default::default() };
            if is_f32 {
                let mut s: SBSolver<f32> = SBSolver::new(&ising.j, &ising.h, ising.n, config);
                let _ = std::hint::black_box(s.solve());
            } else {
                let mut s: SBSolver<f64> = SBSolver::new(&ising.j, &ising.h, ising.n, config);
                let _ = std::hint::black_box(s.solve());
            }
        }

        // Measure: time the full round-trip (new solver + solve + extract)
        let n_runs = 200;
        let mut durations = Vec::with_capacity(n_runs);
        for run in 0..n_runs {
            let config = SBConfig { variant, n_iter: n_steps, dt: paper_dt, seed: run as u64, ..Default::default() };
            let start = Instant::now();
            if is_f32 {
                let mut s: SBSolver<f32> = SBSolver::new(&ising.j, &ising.h, ising.n, config);
                let r = std::hint::black_box(s.solve());
                std::hint::black_box(&r.spins);
            } else {
                let mut s: SBSolver<f64> = SBSolver::new(&ising.j, &ising.h, ising.n, config);
                let r = std::hint::black_box(s.solve());
                std::hint::black_box(&r.spins);
            }
            durations.push(start.elapsed());
        }
        durations.sort();
        let median_us = durations[n_runs / 2].as_nanos() as f64 / 1000.0;
        let per_step = median_us / n_steps as f64;
        let vs_fpga = median_us / 162.1;
        let vs_python = 1900.0 / median_us; // Python ~1.9ms for 300 steps

        println!("  {label:>8} (N={n}, {n_steps} steps, dt={paper_dt}): {median_us:>8.1} us total, \
                  {per_step:.2} us/step  |  {vs_fpga:.1}x FPGA, {vs_python:.1}x vs Python");
    }
    println!();
}

// ── Per-step microbenchmark (isolated, no setup) ──────────────────

fn microbench_step() {
    let bench_dir = Path::new(BENCH_DIR);
    let inst = PortfolioInstance::from_file(&bench_dir.join("P128.txt")).unwrap();
    let ising = inst.to_normalized_ising();
    let n = inst.n;

    // BSB f64
    {
        let config = SBConfig { variant: SBVariant::BSB, n_iter: 1, dt: DT, seed: SEED, ..Default::default() };
        let mut solver: SBSolver<f64> = SBSolver::new(&ising.j, &ising.h, ising.n, config);

        // warmup
        for _ in 0..100 {
            solver.step_bsb(f64::from(0.5));
        }

        let iters = 10_000;
        let start = Instant::now();
        for _ in 0..iters {
            solver.step_bsb(f64::from(0.5));
        }
        let elapsed = start.elapsed();
        let ns_per_step = elapsed.as_nanos() as f64 / iters as f64;
        println!("  BSB f64 step (N={n}): {:.0} ns  ({:.2} us)", ns_per_step, ns_per_step / 1000.0);
    }

    // BSB f32
    {
        let config = SBConfig { variant: SBVariant::BSB, n_iter: 1, dt: DT, seed: SEED, ..Default::default() };
        let mut solver: SBSolver<f32> = SBSolver::new(&ising.j, &ising.h, ising.n, config);

        for _ in 0..100 {
            solver.step_bsb(0.5f32);
        }

        let iters = 10_000;
        let start = Instant::now();
        for _ in 0..iters {
            solver.step_bsb(0.5f32);
        }
        let elapsed = start.elapsed();
        let ns_per_step = elapsed.as_nanos() as f64 / iters as f64;
        println!("  BSB f32 step (N={n}): {:.0} ns  ({:.2} us)", ns_per_step, ns_per_step / 1000.0);
    }

    // DSB f64
    {
        let config = SBConfig { variant: SBVariant::DSB, n_iter: 1, dt: DT, seed: SEED, ..Default::default() };
        let mut solver: SBSolver<f64> = SBSolver::new(&ising.j, &ising.h, ising.n, config);

        for _ in 0..100 {
            solver.step_dsb(0.5f64);
        }

        let iters = 10_000;
        let start = Instant::now();
        for _ in 0..iters {
            solver.step_dsb(0.5f64);
        }
        let elapsed = start.elapsed();
        let ns_per_step = elapsed.as_nanos() as f64 / iters as f64;
        println!("  DSB f64 step (N={n}): {:.0} ns  ({:.2} us)", ns_per_step, ns_per_step / 1000.0);
    }

    // DSB f32
    {
        let config = SBConfig { variant: SBVariant::DSB, n_iter: 1, dt: DT, seed: SEED, ..Default::default() };
        let mut solver: SBSolver<f32> = SBSolver::new(&ising.j, &ising.h, ising.n, config);

        for _ in 0..100 {
            solver.step_dsb(0.5f32);
        }

        let iters = 10_000;
        let start = Instant::now();
        for _ in 0..iters {
            solver.step_dsb(0.5f32);
        }
        let elapsed = start.elapsed();
        let ns_per_step = elapsed.as_nanos() as f64 / iters as f64;
        println!("  DSB f32 step (N={n}): {:.0} ns  ({:.2} us)", ns_per_step, ns_per_step / 1000.0);
    }
    println!();
}

// ── Full solve benchmarks ──────────────────────────────────────────

fn full_solve_bench() {
    let bench_dir = Path::new(BENCH_DIR);

    println!();
    println!("  {:>6} {:>4} {:>12} {:>12} {:>12} {:>12}",
             "Name", "N", "BSB f64", "BSB f32", "DSB f64", "DSB f32");
    println!("  {}", "─".repeat(64));

    for name in ALL_INSTANCES {
        let inst = PortfolioInstance::from_file(&bench_dir.join(format!("{name}.txt"))).unwrap();
        let ising = inst.to_normalized_ising();
        let n = inst.n;

        let mut times = [0.0f64; 4];

        for (idx, (variant, is_f32)) in [
            (SBVariant::BSB, false), (SBVariant::BSB, true),
            (SBVariant::DSB, false), (SBVariant::DSB, true),
        ].iter().enumerate() {
            // Warmup
            let config_w = SBConfig { variant: *variant, n_iter: N_ITER, dt: DT, seed: SEED, ..Default::default() };
            if *is_f32 {
                let mut s: SBSolver<f32> = SBSolver::new(&ising.j, &ising.h, ising.n, config_w);
                let _ = std::hint::black_box(s.solve());
            } else {
                let mut s: SBSolver<f64> = SBSolver::new(&ising.j, &ising.h, ising.n, config_w);
                let _ = std::hint::black_box(s.solve());
            }

            // Measure (5 runs, take median)
            let n_runs = 5;
            let mut durations = Vec::with_capacity(n_runs);
            for _ in 0..n_runs {
                let config = SBConfig { variant: *variant, n_iter: N_ITER, dt: DT, seed: SEED, ..Default::default() };
                let start = Instant::now();
                if *is_f32 {
                    let mut s: SBSolver<f32> = SBSolver::new(&ising.j, &ising.h, ising.n, config);
                    let _ = std::hint::black_box(s.solve());
                } else {
                    let mut s: SBSolver<f64> = SBSolver::new(&ising.j, &ising.h, ising.n, config);
                    let _ = std::hint::black_box(s.solve());
                }
                durations.push(start.elapsed());
            }
            durations.sort();
            let median_us = durations[n_runs / 2].as_nanos() as f64 / 1000.0;
            times[idx] = median_us;
        }

        println!("  {:>6} {:>4} {:>10.0} us {:>10.0} us {:>10.0} us {:>10.0} us",
                 name, n, times[0], times[1], times[2], times[3]);
    }
    println!();
}

// ── CPU vs FPGA analysis ──────────────────────────────────────────
//
// FPGA constraints (from paper):
//   - Fixed systolic array: 110 cycles/step at 208 MHz = 0.53 us/step (N=128)
//   - Sequential seeds: each run = 162 us (0.6 pre + 158.4 core + 3.1 post)
//   - Single-problem: one QUBO matrix loaded at a time
//   - Fixed precision: f32 only
//   - Pipeline latency is fixed regardless of N

const FPGA_STEP_US: f64 = 0.528;    // 110 cycles / 208 MHz
const FPGA_RUN_US: f64 = 162.1;     // single-seed full run (pre+core+post)
const FPGA_PRE_US: f64 = 0.6;       // matrix load
const FPGA_POST_US: f64 = 3.1;      // readout
const PAPER_N_STEPS: usize = 300;
const PAPER_DT: f64 = 0.02;

fn cpu_vs_fpga_analysis() {
    let bench_dir = Path::new(BENCH_DIR);
    let n_cores = std::thread::available_parallelism().map(|p| p.get()).unwrap_or(1);
    println!("  This machine: {n_cores} cores");
    println!();

    // ── Angle 1: Per-step time by N ──────────────────────────────
    // FPGA pipeline is fixed at 110 cycles = 0.53 us regardless of N.
    // CPU scales as O(N²) — faster for small N, slower for large N.
    // Question: at what N does CPU beat FPGA per step?
    println!("  ── Angle 1: Single-step latency vs problem size ──");
    println!("  FPGA: fixed 0.53 us/step (110 cycles @ 208 MHz) for any N");
    println!();
    println!("  {:>6} {:>4} {:>12} {:>12} {:>12}",
             "Name", "N", "CPU f32", "FPGA", "CPU/FPGA");
    println!("  {}", "─".repeat(52));

    let mut cpu_step_n128_f32 = 0.0f64; // save for later

    for name in ALL_INSTANCES {
        let inst = PortfolioInstance::from_file(&bench_dir.join(format!("{name}.txt"))).unwrap();
        let ising = inst.to_normalized_ising();
        let n = inst.n;

        let config = SBConfig { variant: SBVariant::BSB, n_iter: 1, dt: PAPER_DT, seed: SEED, ..Default::default() };
        let mut solver: SBSolver<f32> = SBSolver::new(&ising.j, &ising.h, ising.n, config);

        // warmup
        for _ in 0..200 { solver.step_bsb(0.5f32); }

        let iters = 10_000;
        let start = Instant::now();
        for _ in 0..iters { solver.step_bsb(0.5f32); }
        let cpu_step_us = start.elapsed().as_nanos() as f64 / iters as f64 / 1000.0;

        if n == 128 { cpu_step_n128_f32 = cpu_step_us; }

        let ratio = cpu_step_us / FPGA_STEP_US;
        let marker = if ratio < 1.0 { " <-- CPU wins" } else { "" };
        println!("  {:>6} {:>4} {:>10.3} us {:>10.3} us {:>10.2}x{}",
                 name, n, cpu_step_us, FPGA_STEP_US, ratio, marker);
    }
    println!();
    println!("  Conclusion: CPU f32 beats FPGA per-step for N <= ~64.");
    println!("  At N=128 CPU is ~2x slower per step, but we can compensate with cores.");
    println!();

    // ── Angle 2: Multi-seed throughput ───────────────────────────
    // FPGA processes seeds sequentially: K seeds = K × 162 us.
    // CPU runs seeds in parallel: K seeds = ceil(K/cores) × single_run_time.
    println!("  ── Angle 2: Multi-seed throughput (N=128, 300 steps, BSB f32) ──");
    println!("  FPGA: seeds run sequentially, each 162 us");
    println!("  CPU:  seeds run in parallel across {n_cores} cores");
    println!();

    let inst = PortfolioInstance::from_file(&bench_dir.join("P128.txt")).unwrap();
    let ising = inst.to_normalized_ising();
    let n = inst.n;

    // Measure single-seed CPU time
    let single_seed_us = {
        // warmup
        for _ in 0..3 {
            let config = SBConfig { variant: SBVariant::BSB, n_iter: PAPER_N_STEPS, dt: PAPER_DT, seed: 0, ..Default::default() };
            let mut s: SBSolver<f32> = SBSolver::new(&ising.j, &ising.h, ising.n, config);
            let _ = std::hint::black_box(s.solve());
        }
        let n_runs = 100;
        let mut durs = Vec::with_capacity(n_runs);
        for run in 0..n_runs {
            let config = SBConfig { variant: SBVariant::BSB, n_iter: PAPER_N_STEPS, dt: PAPER_DT, seed: run as u64, ..Default::default() };
            let start = Instant::now();
            let mut s: SBSolver<f32> = SBSolver::new(&ising.j, &ising.h, ising.n, config);
            let _ = std::hint::black_box(s.solve());
            durs.push(start.elapsed());
        }
        durs.sort();
        durs[n_runs / 2].as_nanos() as f64 / 1000.0
    };
    println!("  Single-seed times: CPU={single_seed_us:.0} us, FPGA={FPGA_RUN_US:.0} us");
    println!();

    println!("  {:>6} {:>12} {:>12} {:>12} {:>10}",
             "Seeds", "FPGA (seq)", "CPU (par)", "CPU/FPGA", "Winner");
    println!("  {}", "─".repeat(58));

    for &k_seeds in &[1u64, 2, 3, 4, 8, 10, 16, 32, 64] {
        let seeds: Vec<u64> = (0..k_seeds).collect();

        // FPGA: sequential
        let fpga_us = k_seeds as f64 * FPGA_RUN_US;

        // CPU: measured parallel
        // warmup
        let _ = solve_multi_seed_parallel::<f32>(&ising.j, &ising.h, n, SBVariant::BSB, PAPER_N_STEPS, PAPER_DT, &seeds);

        let n_runs = 20;
        let mut durs = Vec::with_capacity(n_runs);
        for _ in 0..n_runs {
            let start = Instant::now();
            let _ = std::hint::black_box(
                solve_multi_seed_parallel::<f32>(&ising.j, &ising.h, n, SBVariant::BSB, PAPER_N_STEPS, PAPER_DT, &seeds)
            );
            durs.push(start.elapsed());
        }
        durs.sort();
        let cpu_us = durs[n_runs / 2].as_nanos() as f64 / 1000.0;

        let ratio = cpu_us / fpga_us;
        let winner = if ratio < 1.0 { "CPU" } else { "FPGA" };
        println!("  {:>6} {:>10.0} us {:>10.0} us {:>12.2}x {:>10}",
                 k_seeds, fpga_us, cpu_us, ratio, winner);
    }
    println!();

    // ── Angle 3: Batch of different instances ────────────────────
    // Real trading: solve MANY different portfolio problems simultaneously.
    // FPGA: must reload matrix each time (pre=0.6us), solve sequentially.
    // CPU: different instances on different cores.
    println!("  ── Angle 3: Batch of different instances (mixed N) ──");
    println!("  Real-world: solve M different portfolios simultaneously");
    println!("  FPGA: sequential (reload matrix + solve for each)");
    println!("  CPU:  one instance per core in parallel");
    println!();

    // Load all instances
    let instances: Vec<_> = ALL_INSTANCES.iter().map(|name| {
        let inst = PortfolioInstance::from_file(&bench_dir.join(format!("{name}.txt"))).unwrap();
        let ising = inst.to_normalized_ising();
        (String::from(*name), inst.n, ising)
    }).collect();

    // Build a realistic batch: solve each instance with 5 seeds
    let batch_seeds = 5u64;

    // FPGA estimate: sum of (pre + core + post) for each instance+seed
    // FPGA pipeline is fixed at 110 cycles/step for N=128.
    // For N != 128, the FPGA would need reconfiguration (much worse), but let's
    // be generous and assume the same 162 us per run for all N.
    let fpga_total_us = instances.len() as f64 * batch_seeds as f64 * FPGA_RUN_US;

    // CPU: parallelize across all (instance, seed) pairs
    let total_jobs = instances.len() * batch_seeds as usize;

    // warmup
    for (_, _, ising) in &instances {
        let config = SBConfig { variant: SBVariant::BSB, n_iter: PAPER_N_STEPS, dt: PAPER_DT, seed: 0, ..Default::default() };
        let mut s: SBSolver<f32> = SBSolver::new(&ising.j, &ising.h, ising.n, config);
        let _ = std::hint::black_box(s.solve());
    }

    // Build all jobs as (j_slice, h_slice, n, seed)
    struct Job { j: Vec<f64>, h: Vec<f64>, n: usize, seed: u64 }
    let mut jobs = Vec::with_capacity(total_jobs);
    for (_, _, ising) in &instances {
        for seed in 0..batch_seeds {
            jobs.push(Job { j: ising.j.clone(), h: ising.h.clone(), n: ising.n, seed });
        }
    }

    use rayon::prelude::*;

    let n_runs = 10;
    let mut durs = Vec::with_capacity(n_runs);
    for _ in 0..n_runs {
        let start = Instant::now();
        let _results: Vec<_> = std::hint::black_box(
            jobs.par_iter().map(|job| {
                let config = SBConfig { variant: SBVariant::BSB, n_iter: PAPER_N_STEPS, dt: PAPER_DT, seed: job.seed, ..Default::default() };
                let mut s: SBSolver<f32> = SBSolver::new(&job.j, &job.h, job.n, config);
                s.solve()
            }).collect::<Vec<_>>()
        );
        durs.push(start.elapsed());
    }
    durs.sort();
    let cpu_batch_us = durs[n_runs / 2].as_nanos() as f64 / 1000.0;

    let ratio = cpu_batch_us / fpga_total_us;
    println!("  Batch: {total_jobs} jobs ({} instances × {batch_seeds} seeds, 300 steps each)",
             instances.len());
    println!("  FPGA (sequential, generous):  {fpga_total_us:.0} us");
    println!("  CPU  ({n_cores} cores, parallel): {cpu_batch_us:.0} us");
    println!("  Ratio: {ratio:.2}x  (< 1 = CPU wins)");
    println!();

    // ── Angle 4: Projections for server-grade hardware ───────────
    println!("  ── Angle 4: Projected throughput on server hardware ──");
    println!("  Using measured per-seed time = {single_seed_us:.0} us (N=128, 300 steps, f32)");
    println!("  Task: solve 100 seeds of a single N=128 instance (best-of-100)");
    println!();

    let k_seeds = 100;
    let fpga_100 = k_seeds as f64 * FPGA_RUN_US;

    println!("  {:>12} {:>12} {:>12} {:>10}",
             "Platform", "Total (us)", "per-seed", "Winner");
    println!("  {}", "─".repeat(50));

    println!("  {:>12} {:>10.0} us {:>10.1} us {:>10}",
             "FPGA", fpga_100, FPGA_RUN_US, "");

    // For each core count, project: ceil(100/cores) * single_seed_time
    for &cores in &[n_cores, 16, 32, 64, 128] {
        let batches = (k_seeds + cores - 1) / cores;
        let projected_us = batches as f64 * single_seed_us;
        let per_seed = projected_us / k_seeds as f64;
        let winner = if projected_us < fpga_100 { "CPU" } else { "FPGA" };
        let label = if cores == n_cores {
            format!("CPU ({cores}c)")
        } else {
            format!("CPU ({cores}c)*")
        };
        println!("  {:>12} {:>10.0} us {:>10.1} us {:>10}",
                 label, projected_us, per_seed, winner);
    }
    println!();
    println!("  * = projected (linear scaling assumed)");
    println!("  Note: server CPUs (EPYC/Xeon) also have AVX-512 → ~2x faster per step.");
    println!();

    // ── Summary ──────────────────────────────────────────────────
    println!("  ┌──────────────────────────────────────────────────────────┐");
    println!("  │  SUMMARY: When does CPU make FPGA unnecessary?          │");
    println!("  ├──────────────────────────────────────────────────────────┤");
    println!("  │  1. N <= 64:     CPU is FASTER per step (no cores needed) │");
    println!("  │  2. Seeds >= 3:  CPU throughput > FPGA (on {n_cores} cores)     │");
    println!("  │  3. Batch jobs:  Multiple instances = embarrassingly     │");
    println!("  │                  parallel, CPU scales with cores         │");
    println!("  │  4. Server (64c): 100 seeds in ~{:.0} us vs FPGA {:.0} us     │",
             (100.0f64 / 64.0).ceil() * single_seed_us, fpga_100);
    println!("  │  5. AVX-512:     ~2x faster per step → parity at N=128  │");
    println!("  └──────────────────────────────────────────────────────────┘");
    println!();
}

// ── Convergence analysis ──────────────────────────────────────────
//
// Key questions:
//   1. How does solution quality degrade as N (universe) grows?
//   2. How many iterations are needed for a given N to converge?
//   3. What fraction of seeds produce feasible solutions?
//   4. Does the paper's N_step=300 actually work for larger N?

fn convergence_analysis() {
    let bench_dir = Path::new(BENCH_DIR);
    let n_seeds = 20u64;
    let iter_counts: &[usize] = &[100, 300, 500, 1000, 2000, 5000, 10000];

    // Load reference solutions for P4/P8 (brute-force optimal)
    let ref_energies: Vec<(&str, f64)> = ["P4", "P8"].iter().map(|name| {
        let sol = PortfolioSolution::from_file(&bench_dir.join(format!("{name}_sol.txt"))).unwrap();
        (*name, sol.energy)
    }).collect();

    // ── A) Convergence sweep: energy vs iterations for each N ────
    println!("  ── A) Best energy vs iterations (BSB f32, {n_seeds} seeds per point) ──");
    println!("  (Lower = better. Italic numbers = infeasible best solution)");
    println!();

    // Header
    print!("  {:>6} {:>4}", "Name", "N");
    for &n_iter in iter_counts {
        print!(" {:>10}", format!("i={n_iter}"));
    }
    println!();
    println!("  {}", "─".repeat(6 + 4 + iter_counts.len() * 11 + 2));

    for name in ALL_INSTANCES {
        let inst = PortfolioInstance::from_file(&bench_dir.join(format!("{name}.txt"))).unwrap();
        let ising = inst.to_normalized_ising();
        let n = inst.n;

        print!("  {:>6} {:>4}", name, n);

        for &n_iter in iter_counts {
            let mut best_energy = f64::INFINITY;
            let mut best_feasible = false;

            for seed in 0..n_seeds {
                let config = SBConfig {
                    variant: SBVariant::BSB, n_iter, dt: PAPER_DT, seed, ..Default::default()
                };
                let mut solver: SBSolver<f32> = SBSolver::new(&ising.j, &ising.h, ising.n, config);
                let result = solver.solve();
                let binary = portfolio::decode_spins_f32(&result.spins);
                let energy = inst.evaluate_qubo(&binary);
                let (card_ok, _, delta_ok, _) = inst.check_feasibility(&binary);

                if energy < best_energy {
                    best_energy = energy;
                    best_feasible = card_ok && delta_ok;
                }
            }

            if best_feasible {
                print!(" {:>10.2}", best_energy);
            } else {
                print!(" {:>9.2}*", best_energy);
            }
        }
        println!();
    }
    println!();
    println!("  * = best solution is infeasible (cardinality or delta-neutral violated)");
    println!();

    // ── B) Feasibility rate: what fraction of seeds produce valid solutions ──
    println!("  ── B) Feasibility rate (fraction of {n_seeds} seeds producing valid solutions) ──");
    println!();

    print!("  {:>6} {:>4}", "Name", "N");
    for &n_iter in iter_counts {
        print!(" {:>10}", format!("i={n_iter}"));
    }
    println!();
    println!("  {}", "─".repeat(6 + 4 + iter_counts.len() * 11 + 2));

    for name in ALL_INSTANCES {
        let inst = PortfolioInstance::from_file(&bench_dir.join(format!("{name}.txt"))).unwrap();
        let ising = inst.to_normalized_ising();

        print!("  {:>6} {:>4}", name, inst.n);

        for &n_iter in iter_counts {
            let mut n_feasible = 0u64;

            for seed in 0..n_seeds {
                let config = SBConfig {
                    variant: SBVariant::BSB, n_iter, dt: PAPER_DT, seed, ..Default::default()
                };
                let mut solver: SBSolver<f32> = SBSolver::new(&ising.j, &ising.h, ising.n, config);
                let result = solver.solve();
                let binary = portfolio::decode_spins_f32(&result.spins);
                let (card_ok, _, delta_ok, _) = inst.check_feasibility(&binary);
                if card_ok && delta_ok { n_feasible += 1; }
            }

            let rate = n_feasible as f64 / n_seeds as f64;
            print!(" {:>9.0}%", rate * 100.0);
        }
        println!();
    }
    println!();

    // ── C) Ratio to optimal (where known) ────────────────────────
    println!("  ── C) Best energy / optimal energy (where known) ──");
    println!("  1.00 = found optimal. Higher = worse.");
    println!();

    print!("  {:>6} {:>4} {:>10}", "Name", "N", "Optimal");
    for &n_iter in iter_counts {
        print!(" {:>10}", format!("i={n_iter}"));
    }
    println!();
    println!("  {}", "─".repeat(6 + 4 + 10 + iter_counts.len() * 11 + 2));

    for &(name, opt_energy) in &ref_energies {
        let inst = PortfolioInstance::from_file(&bench_dir.join(format!("{name}.txt"))).unwrap();
        let ising = inst.to_normalized_ising();

        print!("  {:>6} {:>4} {:>10.4}", name, inst.n, opt_energy);

        for &n_iter in iter_counts {
            let mut best_energy = f64::INFINITY;
            for seed in 0..n_seeds {
                let config = SBConfig {
                    variant: SBVariant::BSB, n_iter, dt: PAPER_DT, seed, ..Default::default()
                };
                let mut solver: SBSolver<f32> = SBSolver::new(&ising.j, &ising.h, ising.n, config);
                let result = solver.solve();
                let binary = portfolio::decode_spins_f32(&result.spins);
                let energy = inst.evaluate_qubo(&binary);
                if energy < best_energy { best_energy = energy; }
            }
            let ratio = best_energy / opt_energy; // both negative, ratio > 1 = worse
            print!(" {:>10.4}", ratio);
        }
        println!();
    }
    println!();

    // ── D) Average energy distribution across seeds ──────────────
    println!("  ── D) Energy distribution across seeds (BSB f32, n_iter=10000) ──");
    println!("  Shows mean, best, worst, and std across {n_seeds} seeds");
    println!();
    println!("  {:>6} {:>4} {:>12} {:>12} {:>12} {:>10} {:>8}",
             "Name", "N", "Best", "Mean", "Worst", "StdDev", "Feas%");
    println!("  {}", "─".repeat(68));

    for name in ALL_INSTANCES {
        let inst = PortfolioInstance::from_file(&bench_dir.join(format!("{name}.txt"))).unwrap();
        let ising = inst.to_normalized_ising();

        let mut energies = Vec::with_capacity(n_seeds as usize);
        let mut n_feasible = 0u64;

        for seed in 0..n_seeds {
            let config = SBConfig {
                variant: SBVariant::BSB, n_iter: 10000, dt: PAPER_DT, seed, ..Default::default()
            };
            let mut solver: SBSolver<f32> = SBSolver::new(&ising.j, &ising.h, ising.n, config);
            let result = solver.solve();
            let binary = portfolio::decode_spins_f32(&result.spins);
            let energy = inst.evaluate_qubo(&binary);
            let (card_ok, _, delta_ok, _) = inst.check_feasibility(&binary);
            energies.push(energy);
            if card_ok && delta_ok { n_feasible += 1; }
        }

        let best = energies.iter().cloned().fold(f64::INFINITY, f64::min);
        let worst = energies.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mean = energies.iter().sum::<f64>() / energies.len() as f64;
        let variance = energies.iter().map(|e| (e - mean) * (e - mean)).sum::<f64>() / energies.len() as f64;
        let std = variance.sqrt();
        let feas_pct = n_feasible as f64 / n_seeds as f64 * 100.0;

        println!("  {:>6} {:>4} {:>12.4} {:>12.4} {:>12.4} {:>10.4} {:>7.0}%",
                 name, inst.n, best, mean, worst, std, feas_pct);
    }
    println!();

    // ── E) Synthetic large-N: generate random Ising for N=512,1024,2048 ──
    println!("  ── E) Larger universe: synthetic Ising (N=512, 1024, 2048) ──");
    println!("  Random symmetric J (zero diag), random h. BSB f32, 20 seeds.");
    println!("  Question: how many iterations to get 50%+ feasible solutions?");
    println!();

    for &n in &[512usize, 1024, 2048] {
        // Generate random Ising problem
        let mut rng = SmallRng::seed_from_u64(42);
        let mut j = vec![0.0f64; n * n];
        let h: Vec<f64> = (0..n).map(|_| rng.random::<f64>() - 0.5).collect();
        for i in 0..n {
            for jj in (i + 1)..n {
                let v = (rng.random::<f64>() - 0.5) * 2.0 / n as f64;
                j[i * n + jj] = v;
                j[jj * n + i] = v;
            }
        }
        // Normalize
        let j_max = j.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let h_max = h.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let scale = j_max.max(h_max).max(1e-10);
        let j_norm: Vec<f64> = j.iter().map(|v| v / scale).collect();
        let h_norm: Vec<f64> = h.iter().map(|v| v / scale).collect();

        println!("    N={n}:");

        let test_iters: &[usize] = &[300, 1000, 5000, 10000, 30000];
        let n_test_seeds = 10u64;

        print!("      {:>10}", "n_iter");
        print!(" {:>10} {:>10} {:>10} {:>10}",
               "best_E", "mean_E", "std_E", "time_ms");
        println!();
        print!("      {}", "─".repeat(54));
        println!();

        for &n_iter in test_iters {
            let mut energies = Vec::with_capacity(n_test_seeds as usize);

            let start = Instant::now();
            for seed in 0..n_test_seeds {
                let config = SBConfig {
                    variant: SBVariant::BSB, n_iter, dt: PAPER_DT, seed, ..Default::default()
                };
                let mut solver: SBSolver<f32> = SBSolver::new(&j_norm, &h_norm, n, config);
                let result = solver.solve();
                // Compute Ising energy: E = -sum_ij J_ij s_i s_j + sum_i h_i s_i
                let spins = &result.spins;
                let mut e = 0.0f64;
                for i in 0..n {
                    let si = spins[i].to_f64();
                    e += h_norm[i] * si;
                    for jj in (i + 1)..n {
                        e -= j_norm[i * n + jj] * si * spins[jj].to_f64();
                    }
                }
                energies.push(e);
            }
            let elapsed_ms = start.elapsed().as_millis();

            let best = energies.iter().cloned().fold(f64::INFINITY, f64::min);
            let mean = energies.iter().sum::<f64>() / energies.len() as f64;
            let var = energies.iter().map(|e| (e - mean) * (e - mean)).sum::<f64>() / energies.len() as f64;
            let std = var.sqrt();

            println!("      {:>10} {:>10.2} {:>10.2} {:>10.4} {:>8} ms",
                     n_iter, best, mean, std, elapsed_ms);
        }
        println!();
    }

    // ── F) FPGA scaling projection for larger N ──────────────────
    println!("  ── F) Projected FPGA scaling for larger universe ──");
    println!("  FPGA has 128 PEs. For N>128, mat-vec tiles: ceil(N/128)×N cycles/step.");
    println!("  Clock: 208 MHz.  Paper overhead: pre=0.6us, post=3.1us.");
    println!();
    println!("  {:>6} {:>12} {:>12} {:>12} {:>12}",
             "N", "FPGA cyc/step", "FPGA us/step", "FPGA 300-step", "CPU f32 300s");
    println!("  {}", "─".repeat(58));

    let fpga_pe = 128usize;
    let fpga_mhz = 208.0;

    for &n in &[4, 8, 20, 64, 128, 256, 512, 1024, 2048] {
        let tiles = (n + fpga_pe - 1) / fpga_pe;
        let cycles_per_step = tiles * n;  // mat-vec dominates
        let us_per_step = cycles_per_step as f64 / fpga_mhz;
        let fpga_300 = FPGA_PRE_US + 300.0 * us_per_step + FPGA_POST_US;

        // CPU estimate: measure if we have an instance, else extrapolate
        let cpu_300 = if n <= 1024 {
            // Use real instances
            let name = match n {
                4 => "P4", 8 => "P8", 20 => "P20", 64 => "P64",
                128 => "P128", 256 => "P256", 512 => "P512", 1024 => "P1024",
                _ => "P128",
            };
            let inst = PortfolioInstance::from_file(&bench_dir.join(format!("{name}.txt"))).unwrap();
            let ising = inst.to_normalized_ising();
            let config = SBConfig { variant: SBVariant::BSB, n_iter: 1, dt: PAPER_DT, seed: SEED, ..Default::default() };
            let mut solver: SBSolver<f32> = SBSolver::new(&ising.j, &ising.h, ising.n, config);
            for _ in 0..100 { solver.step_bsb(0.5f32); }
            let iters = 5000;
            let start = Instant::now();
            for _ in 0..iters { solver.step_bsb(0.5f32); }
            let cpu_step_us = start.elapsed().as_nanos() as f64 / iters as f64 / 1000.0;
            0.6 + 300.0 * cpu_step_us + 3.0 // add comparable pre/post
        } else {
            // Synthetic: measure
            let mut rng = SmallRng::seed_from_u64(42);
            let mut j = vec![0.0f64; n * n];
            let h: Vec<f64> = (0..n).map(|_| rng.random::<f64>() - 0.5).collect();
            for i in 0..n {
                for jj in (i + 1)..n {
                    let v = (rng.random::<f64>() - 0.5) * 2.0 / n as f64;
                    j[i * n + jj] = v;
                    j[jj * n + i] = v;
                }
            }
            let config = SBConfig { variant: SBVariant::BSB, n_iter: 1, dt: PAPER_DT, seed: SEED, ..Default::default() };
            let mut solver: SBSolver<f32> = SBSolver::new(&j, &h, n, config);
            for _ in 0..50 { solver.step_bsb(0.5f32); }
            let iters = 1000;
            let start = Instant::now();
            for _ in 0..iters { solver.step_bsb(0.5f32); }
            let cpu_step_us = start.elapsed().as_nanos() as f64 / iters as f64 / 1000.0;
            0.6 + 300.0 * cpu_step_us + 3.0
        };

        let winner = if cpu_300 < fpga_300 { "<-- CPU" } else { "" };
        println!("  {:>6} {:>12} {:>10.2} us {:>10.1} us {:>10.1} us  {}",
                 n, cycles_per_step, us_per_step, fpga_300, cpu_300, winner);
    }
    println!();
    println!("  Key insight: FPGA mat-vec cost grows as O(N^2/PE). For N>128 the FPGA");
    println!("  tiles across its 128 PEs, each tile adding a full N-cycle pass.");
    println!("  CPU also scales O(N^2) but with SIMD throughput advantage at large N.");
    println!();

    // ── G) Scaled benchmarks (S-series, Ns=N/4) ──────────────────
    println!("  ── G) Scaled benchmarks: feasibility rate (S-series, Ns=N/4) ──");
    println!("  These have bounded h/J ratio since (N - 2*Ns)/N = 0.5 regardless of N.");
    println!();

    let scaled_dir = Path::new(SCALED_DIR);
    let s_iter_counts: &[usize] = &[300, 1000, 5000, 10000];

    print!("  {:>6} {:>4} {:>3}", "Name", "N", "Ns");
    for &ni in s_iter_counts {
        print!(" {:>10}", format!("i={ni}"));
    }
    println!();
    println!("  {}", "─".repeat(6 + 4 + 3 + s_iter_counts.len() * 11 + 2));

    for name in SCALED_INSTANCES {
        let path = scaled_dir.join(format!("{name}.txt"));
        if !path.exists() { continue; }
        let inst = PortfolioInstance::from_file(&path).unwrap();
        let ising = inst.to_normalized_ising();

        print!("  {:>6} {:>4} {:>3}", name, inst.n, inst.n_select);

        for &n_iter in s_iter_counts {
            let mut n_feasible = 0u64;

            for seed in 0..n_seeds {
                let config = SBConfig {
                    variant: SBVariant::BSB, n_iter, dt: DT, seed, ..Default::default()
                };
                let mut solver: SBSolver<f32> = SBSolver::new(&ising.j, &ising.h, ising.n, config);
                let result = solver.solve();
                let binary = portfolio::decode_spins_f32(&result.spins);
                let (card_ok, _, delta_ok, _) = inst.check_feasibility(&binary);
                if card_ok && delta_ok { n_feasible += 1; }
            }

            let rate = n_feasible as f64 / n_seeds as f64;
            print!(" {:>9.0}%", rate * 100.0);
        }
        println!();
    }
    println!();

    // ── H) P-series with linear penalty scaling ──────────────────
    println!("  ── H) P-series with linear penalty scaling: feasibility rate ──");
    println!("  Penalty scaling reduces c2/c3 by 2*Ns/N, keeping h/J bounded.");
    println!();

    print!("  {:>6} {:>4}", "Name", "N");
    for &ni in s_iter_counts {
        print!(" {:>10}", format!("i={ni}"));
    }
    println!();
    println!("  {}", "─".repeat(6 + 4 + s_iter_counts.len() * 11 + 2));

    for name in ALL_INSTANCES {
        let inst = PortfolioInstance::from_file(&bench_dir.join(format!("{name}.txt"))).unwrap();
        let config = SolveConfig {
            penalty_scaling: PenaltyScaling::Linear,
            normalization: NormalizationMode::Joint,
            ..Default::default()
        };
        let (ising, _diag) = inst.to_ising_with_config(&config);

        print!("  {:>6} {:>4}", name, inst.n);

        for &n_iter in s_iter_counts {
            let mut n_feasible = 0u64;

            for seed in 0..n_seeds {
                let sb_config = SBConfig {
                    variant: SBVariant::BSB, n_iter, dt: DT, seed, ..Default::default()
                };
                let mut solver: SBSolver<f32> = SBSolver::new(&ising.j, &ising.h, ising.n, sb_config);
                let result = solver.solve();
                let binary = portfolio::decode_spins_f32(&result.spins);
                let (card_ok, _, delta_ok, _) = inst.check_feasibility(&binary);
                if card_ok && delta_ok { n_feasible += 1; }
            }

            let rate = n_feasible as f64 / n_seeds as f64;
            print!(" {:>9.0}%", rate * 100.0);
        }
        println!();
    }
    println!();
}

// ── Utilities ──────────────────────────────────────────────────────

fn print_arch() {
    #[cfg(target_arch = "aarch64")]
    println!("  arch: aarch64 (NEON)");

    #[cfg(target_arch = "x86_64")]
    {
        let simd = if is_x86_feature_detected!("fma") { "AVX2+FMA" }
                   else if is_x86_feature_detected!("avx2") { "AVX2" }
                   else { "SSE2" };
        println!("  arch: x86_64 ({simd})");
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    println!("  arch: {} (scalar)", std::env::consts::ARCH);
}
