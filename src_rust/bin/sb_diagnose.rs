#![allow(unused)]

//! c2 x c3 grid sweep for SB portfolio solver.
//!
//! Usage:
//!   sb_diagnose [OPTIONS]
//!
//! All solver parameters from the paper are fixed by default (dt=0.02, delta=1.0,
//! BSB, f32, xi=auto). The tool sweeps c2 and c3 over a configurable grid.
//!
//! Options:
//!   --n N              Number of stocks (default: 128)
//!   --ns NS            Stocks to select (default: 4)
//!   --dt DT            Time step (default: 0.02, paper value)
//!   --n-iter N         Solver iterations (default: 500)
//!   --n-instances N    Number of random instances (default: 1000)
//!   --seeds N          Solver seeds per instance (default: 10)
//!   --n-random N       Random combinations per instance for baseline (default: 1000)
//!   --c1 LIST          Comma-separated c1 values (default: 1.0)
//!   --c2 LIST          Comma-separated c2 values (default: 0.01,0.02,0.05,0.1,0.2,0.5,1,2,5,10)
//!   --c3 LIST          Comma-separated c3 values (default: 0.01,0.02,0.05,0.1,0.2,0.5,1,2,5,10)
//!   --penalty-scaling S  Penalty scaling: none, linear, sqrt (default: linear)
//!   --normalization S    Normalization: joint, separate (default: separate)
//!   --h-balance F        h_balance for separate normalization (default: auto = 2/N)

#[path = "../bench.rs"]
mod bench;
#[path = "../simd_ops.rs"]
mod simd_ops;
#[path = "../portfolio.rs"]
mod portfolio;
#[path = "../sb_solver.rs"]
mod sb_solver;

use portfolio::{PortfolioInstance, SolveConfig, PenaltyScaling, NormalizationMode};
use sb_solver::{SBConfig, SBSolver, SBVariant};
use rayon::prelude::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn parse_f64_list(s: &str) -> Vec<f64> {
    s.split(',').map(|v| v.trim().parse::<f64>().expect("bad float")).collect()
}

fn get_arg(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1).cloned())
}

/// Generate a random combination of k items from 0..n as a binary vector.
fn random_combination(n: usize, k: usize, rng: &mut impl Rng) -> Vec<u8> {
    let mut pool: Vec<usize> = (0..n).collect();
    for i in 0..k {
        let j = rng.random_range(i..n);
        pool.swap(i, j);
    }
    let mut binary = vec![0u8; n];
    for &idx in &pool[..k] {
        binary[idx] = 1;
    }
    binary
}

/// Evaluate QUBO energy given a pre-built Q matrix and binary vector.
fn evaluate_qubo_binary(q: &[f64], binary: &[u8], n: usize) -> f64 {
    let mut energy = 0.0;
    for i in 0..n {
        if binary[i] == 0 { continue; }
        for j in 0..n {
            if binary[j] == 0 { continue; }
            energy += q[i * n + j];
        }
    }
    energy
}

fn main() {
    let args: Vec<String> = std::env::args().collect();

    let n_stocks: usize     = get_arg(&args, "--n").map(|s| s.parse().unwrap()).unwrap_or(128);
    let n_select: usize     = get_arg(&args, "--ns").map(|s| s.parse().unwrap()).unwrap_or(4);
    let dt: f64             = get_arg(&args, "--dt").map(|s| s.parse().unwrap()).unwrap_or(0.02);
    let n_iter: usize       = get_arg(&args, "--n-iter").map(|s| s.parse().unwrap()).unwrap_or(500);
    let n_instances: usize  = get_arg(&args, "--n-instances").map(|s| s.parse().unwrap()).unwrap_or(1000);
    let seeds: u64          = get_arg(&args, "--seeds").map(|s| s.parse().unwrap()).unwrap_or(10);
    let n_random: usize     = get_arg(&args, "--n-random").map(|s| s.parse().unwrap()).unwrap_or(1000);

    let c1_values: Vec<f64> = get_arg(&args, "--c1")
        .map(|s| parse_f64_list(&s))
        .unwrap_or_else(|| vec![1.0]);
    let c2_values: Vec<f64> = get_arg(&args, "--c2")
        .map(|s| parse_f64_list(&s))
        .unwrap_or_else(|| vec![0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]);
    let c3_values: Vec<f64> = get_arg(&args, "--c3")
        .map(|s| parse_f64_list(&s))
        .unwrap_or_else(|| vec![0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]);

    let penalty_scaling = match get_arg(&args, "--penalty-scaling")
        .unwrap_or_else(|| "linear".into()).as_str()
    {
        "none" => PenaltyScaling::None,
        "linear" => PenaltyScaling::Linear,
        "sqrt" => PenaltyScaling::Sqrt,
        other => { eprintln!("Unknown --penalty-scaling: {other}"); std::process::exit(1); }
    };

    let h_balance_auto = 2.0 / n_stocks as f64;
    let h_balance: f64 = get_arg(&args, "--h-balance")
        .map(|s| s.parse().expect("bad --h-balance"))
        .unwrap_or(h_balance_auto);
    let normalization = match get_arg(&args, "--normalization")
        .unwrap_or_else(|| "separate".into()).as_str()
    {
        "joint" => NormalizationMode::Joint,
        "separate" => NormalizationMode::Separate { h_balance },
        other => { eprintln!("Unknown --normalization: {other}"); std::process::exit(1); }
    };

    let ps_label = match penalty_scaling {
        PenaltyScaling::None => "none",
        PenaltyScaling::Linear => "linear",
        PenaltyScaling::Sqrt => "sqrt",
    };
    let norm_label = match normalization {
        NormalizationMode::Joint => "joint".to_string(),
        NormalizationMode::Separate { h_balance } => format!("separate(h_bal={h_balance})"),
    };

    eprintln!("=== SB c1 x c2 x c3 Grid Sweep ===");
    eprintln!("  N={n_stocks}, Ns={n_select}, dt={dt}, n_iter={n_iter}");
    eprintln!("  penalty_scaling={ps_label}, normalization={norm_label}");
    eprintln!("  {n_instances} instances x {seeds} seeds = {} runs per cell",
              n_instances as u64 * seeds);
    eprintln!("  Random baseline: {n_random} combos per instance");
    eprintln!("  c1: {:?}", c1_values);
    eprintln!("  c2: {:?}", c2_values);
    eprintln!("  c3: {:?}", c3_values);
    let total_cells = c1_values.len() * c2_values.len() * c3_values.len();
    eprintln!("  Grid: {}x{}x{} = {} cells", c1_values.len(), c2_values.len(), c3_values.len(), total_cells);
    eprintln!();

    // Generate instances
    eprint!("  Generating {n_instances} instances...");
    let instances: Vec<PortfolioInstance> = (0..n_instances)
        .map(|i| PortfolioInstance::generate(n_stocks, n_select, i as u64, 1.0, 2.0, 2.0))
        .collect();
    eprintln!(" done.");

    // Pre-generate random combinations per instance (independent of c2/c3)
    eprint!("  Generating {n_random} random combos per instance...");
    let random_combos: Vec<Vec<Vec<u8>>> = (0..n_instances)
        .map(|i| {
            let mut rng = StdRng::seed_from_u64(1_000_000 + i as u64);
            (0..n_random)
                .map(|_| random_combination(n_stocks, n_select, &mut rng))
                .collect()
        })
        .collect();
    eprintln!(" done.");

    // h/J ratio distribution (using representative config from sweep)
    {
        let diag_c1 = c1_values[c1_values.len() / 2];
        let diag_c2 = c2_values[c2_values.len() / 2];
        let diag_c3 = c3_values[c3_values.len() / 2];
        let diag_config = SolveConfig {
            penalty_scaling,
            normalization,
            c1_override: Some(diag_c1),
            c2_override: Some(diag_c2),
            c3_override: Some(diag_c3),
        };
        let (c2_eff, c3_eff) = instances[0].effective_penalties(&diag_config);
        let mut ratios: Vec<f64> = instances.iter()
            .map(|inst| {
                let (_, diag) = inst.to_ising_with_config(&diag_config);
                diag.h_j_ratio
            })
            .collect();
        ratios.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mean = ratios.iter().sum::<f64>() / ratios.len() as f64;
        let p5 = ratios[ratios.len() * 5 / 100];
        let p50 = ratios[ratios.len() / 2];
        let p95 = ratios[ratios.len() * 95 / 100];
        eprintln!("  h/J ratio (c1={diag_c1}, c2={diag_c2}, c3={diag_c3}, c2_eff={c2_eff:.4}, c3_eff={c3_eff:.4}):");
        eprintln!("    mean={mean:.1}, p50={p50:.1}, p5={p5:.1}, p95={p95:.1}");
        eprintln!();
    }

    let nc1 = c1_values.len();
    let nc2 = c2_values.len();
    let nc3 = c3_values.len();
    let grid_size = nc1 * nc2 * nc3;
    let mut feas_grid = vec![0.0f64; grid_size];
    let mut sel_grid = vec![0.0f64; grid_size];
    let mut energy_sb_grid = vec![0.0f64; grid_size];
    let mut energy_rand_grid = vec![0.0f64; grid_size];

    // Sweep
    eprint!("  Sweeping");
    for (ic1, &c1) in c1_values.iter().enumerate() {
        for (ic2, &c2) in c2_values.iter().enumerate() {
            for (ic3, &c3) in c3_values.iter().enumerate() {
                let idx = ic1 * nc2 * nc3 + ic2 * nc3 + ic3;
                let results: Vec<(u64, f64, u64, f64, f64)> = instances.par_iter()
                    .enumerate()
                    .map(|(inst_idx, inst)| {
                        let solve_cfg = SolveConfig {
                            penalty_scaling,
                            normalization,
                            c1_override: Some(c1),
                            c2_override: Some(c2),
                            c3_override: Some(c3),
                        };
                        let (ising, _) = inst.to_ising_with_config(&solve_cfg);
                        let q = inst.build_qubo_with_config(&solve_cfg);

                        let mut feas = 0u64;
                        let mut sel = 0.0f64;
                        let mut runs = 0u64;
                        let mut best_sb_energy = f64::INFINITY;
                        for seed in 0..seeds {
                            let sb_config = SBConfig {
                                variant: SBVariant::BSB,
                                n_iter,
                                dt,
                                seed,
                                ..Default::default()
                            };
                            let mut solver: SBSolver<f32> = SBSolver::new(
                                &ising.j, &ising.h, ising.n, sb_config
                            );
                            let result = solver.solve();
                            let binary = portfolio::decode_spins_f32(&result.spins);
                            let energy = evaluate_qubo_binary(&q, &binary, n_stocks);
                            if energy < best_sb_energy { best_sb_energy = energy; }
                            let (card_ok, n_sel, delta_ok, _) = inst.check_feasibility(&binary);
                            if card_ok && delta_ok { feas += 1; }
                            sel += n_sel as f64;
                            runs += 1;
                        }

                        // Random baseline: evaluate pre-generated combos with this QUBO
                        let mut best_rand_energy = f64::INFINITY;
                        for combo in &random_combos[inst_idx] {
                            let energy = evaluate_qubo_binary(&q, combo, n_stocks);
                            if energy < best_rand_energy { best_rand_energy = energy; }
                        }

                        (feas, sel, runs, best_sb_energy, best_rand_energy)
                    })
                    .collect();

                let total_feas: u64 = results.iter().map(|r| r.0).sum();
                let total_sel: f64 = results.iter().map(|r| r.1).sum();
                let total_runs: u64 = results.iter().map(|r| r.2).sum();
                let avg_best_sb: f64 = results.iter().map(|r| r.3).sum::<f64>() / n_instances as f64;
                let avg_best_rand: f64 = results.iter().map(|r| r.4).sum::<f64>() / n_instances as f64;
                feas_grid[idx] = 100.0 * total_feas as f64 / total_runs as f64;
                sel_grid[idx] = total_sel / total_runs as f64;
                energy_sb_grid[idx] = avg_best_sb;
                energy_rand_grid[idx] = avg_best_rand;
            }
        }
        eprint!(".");
    }
    eprintln!(" done.");
    eprintln!();

    // Helper: print a c2 x c3 heatmap slice for a given c1 index
    let print_heatmap_pct = |title: &str, grid: &[f64], ic1: usize| {
        println!("{title}");
        println!();
        print!("{:>6}", "c2\\c3");
        for &c3 in &c3_values { print!(" {:>6}", format!("{c3:.2}")); }
        println!();
        println!("{}", "─".repeat(6 + nc3 * 7));
        for (ic2, &c2) in c2_values.iter().enumerate() {
            print!("{:>6}", format!("{c2:.2}"));
            for ic3 in 0..nc3 {
                let v = grid[ic1 * nc2 * nc3 + ic2 * nc3 + ic3];
                print!(" {:>5.1}%", v);
            }
            println!();
        }
        println!();
    };

    let print_heatmap_f1 = |title: &str, grid: &[f64], ic1: usize| {
        println!("{title}");
        println!();
        print!("{:>6}", "c2\\c3");
        for &c3 in &c3_values { print!(" {:>6}", format!("{c3:.2}")); }
        println!();
        println!("{}", "─".repeat(6 + nc3 * 7));
        for (ic2, &c2) in c2_values.iter().enumerate() {
            print!("{:>6}", format!("{c2:.2}"));
            for ic3 in 0..nc3 {
                print!(" {:>6.1}", grid[ic1 * nc2 * nc3 + ic2 * nc3 + ic3]);
            }
            println!();
        }
        println!();
    };

    let print_heatmap_e = |title: &str, grid: &[f64], ic1: usize| {
        println!("{title}");
        println!();
        print!("{:>6}", "c2\\c3");
        for &c3 in &c3_values { print!(" {:>9}", format!("{c3:.2}")); }
        println!();
        println!("{}", "─".repeat(6 + nc3 * 10));
        for (ic2, &c2) in c2_values.iter().enumerate() {
            print!("{:>6}", format!("{c2:.2}"));
            for ic3 in 0..nc3 {
                print!(" {:>9.3}", grid[ic1 * nc2 * nc3 + ic2 * nc3 + ic3]);
            }
            println!();
        }
        println!();
    };

    // Print heatmaps per c1 slice
    for (ic1, &c1) in c1_values.iter().enumerate() {
        let c1_tag = if nc1 > 1 { format!(", c1={c1}") } else { String::new() };

        print_heatmap_pct(
            &format!("Feasibility % (N={n_stocks}, Ns={n_select}, dt={dt}, n_iter={n_iter}, {n_instances}inst x {seeds}seeds, ps={ps_label}, norm={norm_label}{c1_tag})"),
            &feas_grid, ic1,
        );
        print_heatmap_f1(
            &format!("Mean stocks selected (target Ns={n_select}{c1_tag})"),
            &sel_grid, ic1,
        );
        print_heatmap_e(
            &format!("Avg best QUBO energy — SB ({seeds} seeds, {n_instances} inst{c1_tag})"),
            &energy_sb_grid, ic1,
        );
        print_heatmap_e(
            &format!("Avg best QUBO energy — Random ({n_random} combos, {n_instances} inst{c1_tag})"),
            &energy_rand_grid, ic1,
        );

        // SB improvement over random
        println!("SB improvement over Random (random - sb; positive = SB better{c1_tag})");
        println!();
        print!("{:>6}", "c2\\c3");
        for &c3 in &c3_values { print!(" {:>9}", format!("{c3:.2}")); }
        println!();
        println!("{}", "─".repeat(6 + nc3 * 10));
        for (ic2, &c2) in c2_values.iter().enumerate() {
            print!("{:>6}", format!("{c2:.2}"));
            for ic3 in 0..nc3 {
                let idx = ic1 * nc2 * nc3 + ic2 * nc3 + ic3;
                let diff = energy_rand_grid[idx] - energy_sb_grid[idx];
                print!(" {:>+9.3}", diff);
            }
            println!();
        }
        println!();
    }

    // CSV output to stderr for easy parsing
    eprintln!("CSV: c1,c2,c3,c2_eff,c3_eff,feas_pct,mean_sel,avg_best_sb,avg_best_rand");
    for (ic1, &c1) in c1_values.iter().enumerate() {
        for (ic2, &c2) in c2_values.iter().enumerate() {
            for (ic3, &c3) in c3_values.iter().enumerate() {
                let idx = ic1 * nc2 * nc3 + ic2 * nc3 + ic3;
                let (c2_eff, c3_eff) = instances[0].effective_penalties(&SolveConfig {
                    penalty_scaling,
                    normalization,
                    c1_override: Some(c1),
                    c2_override: Some(c2),
                    c3_override: Some(c3),
                });
                eprintln!("{c1},{c2},{c3},{c2_eff:.4},{c3_eff:.4},{:.2},{:.2},{:.6},{:.6}",
                          feas_grid[idx],
                          sel_grid[idx],
                          energy_sb_grid[idx],
                          energy_rand_grid[idx]);
            }
        }
    }
}
