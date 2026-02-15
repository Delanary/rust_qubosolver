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
    PortfolioInstance, SolveConfig, PenaltyScaling, NormalizationMode, IsingDiagnostics,
};
use sb_solver::{Float, SBConfig, SBSolver, SBVariant, solve_multi_seed_parallel};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

// ── Sweep configuration ──────────────────────────────────────────

struct SweepConfig {
    instances: Vec<String>,
    penalty_scalings: Vec<PenaltyScaling>,
    normalizations: Vec<NormalizationMode>,
    c2_overrides: Vec<Option<f64>>,
    c3_overrides: Vec<Option<f64>>,
    dts: Vec<f64>,
    n_iters: Vec<usize>,
    variants: Vec<SBVariant>,
    n_seeds: u64,
}

impl SweepConfig {
    fn total_configs(&self) -> usize {
        self.instances.len()
            * self.penalty_scalings.len()
            * self.normalizations.len()
            * self.c2_overrides.len()
            * self.c3_overrides.len()
            * self.dts.len()
            * self.n_iters.len()
            * self.variants.len()
    }
}

// ── Presets ───────────────────────────────────────────────────────

fn preset_quick() -> SweepConfig {
    SweepConfig {
        instances: vec![
            "P20".into(), "P64".into(), "P128".into(),
            "S64".into(), "S128".into(),
        ],
        penalty_scalings: vec![PenaltyScaling::None, PenaltyScaling::Linear],
        normalizations: vec![
            NormalizationMode::Joint,
            NormalizationMode::Separate { h_balance: 5.0 },
        ],
        c2_overrides: vec![None],
        c3_overrides: vec![None],
        dts: vec![0.05],
        n_iters: vec![5000, 10000],
        variants: vec![SBVariant::BSB],
        n_seeds: 20,
    }
}

fn preset_full() -> SweepConfig {
    SweepConfig {
        instances: vec![
            "P20".into(), "P64".into(), "P128".into(), "P256".into(),
            "S64".into(), "S128".into(), "S256".into(),
        ],
        penalty_scalings: vec![
            PenaltyScaling::None, PenaltyScaling::Linear, PenaltyScaling::Sqrt,
        ],
        normalizations: vec![
            NormalizationMode::Joint,
            NormalizationMode::Separate { h_balance: 1.0 },
            NormalizationMode::Separate { h_balance: 5.0 },
            NormalizationMode::Separate { h_balance: 10.0 },
        ],
        c2_overrides: vec![None],
        c3_overrides: vec![None],
        dts: vec![0.02, 0.05],
        n_iters: vec![1000, 5000, 10000, 20000],
        variants: vec![SBVariant::BSB, SBVariant::DSB],
        n_seeds: 20,
    }
}

fn preset_c2_sweep() -> SweepConfig {
    SweepConfig {
        instances: vec![
            "P64".into(), "P128".into(), "S128".into(),
        ],
        penalty_scalings: vec![PenaltyScaling::None, PenaltyScaling::Linear],
        normalizations: vec![NormalizationMode::Joint],
        c2_overrides: vec![
            Some(0.05), Some(0.1), Some(0.2), Some(0.5), Some(1.0), Some(2.0),
        ],
        c3_overrides: vec![
            Some(0.05), Some(0.1), Some(0.2), Some(0.5), Some(1.0), Some(2.0),
        ],
        dts: vec![0.05],
        n_iters: vec![10000],
        variants: vec![SBVariant::BSB],
        n_seeds: 20,
    }
}

fn preset_large() -> SweepConfig {
    SweepConfig {
        instances: vec![
            "P128".into(), "P256".into(), "P512".into(), "P1024".into(),
            "S128".into(), "S256".into(), "S512".into(),
        ],
        penalty_scalings: vec![PenaltyScaling::Linear, PenaltyScaling::Sqrt],
        normalizations: vec![
            NormalizationMode::Joint,
            NormalizationMode::Separate { h_balance: 5.0 },
        ],
        c2_overrides: vec![None],
        c3_overrides: vec![None],
        dts: vec![0.05],
        n_iters: vec![5000, 10000, 20000],
        variants: vec![SBVariant::BSB],
        n_seeds: 20,
    }
}

// ── Display helpers ──────────────────────────────────────────────

fn ps_str(ps: PenaltyScaling) -> &'static str {
    match ps {
        PenaltyScaling::None => "none",
        PenaltyScaling::Linear => "linear",
        PenaltyScaling::Sqrt => "sqrt",
    }
}

fn norm_str(nm: NormalizationMode) -> &'static str {
    match nm {
        NormalizationMode::Joint => "joint",
        NormalizationMode::Separate { .. } => "separate",
    }
}

fn h_balance_val(nm: NormalizationMode) -> f64 {
    match nm {
        NormalizationMode::Joint => 1.0,
        NormalizationMode::Separate { h_balance } => h_balance,
    }
}

fn variant_str(v: SBVariant) -> &'static str {
    match v {
        SBVariant::BSB => "BSB",
        SBVariant::DSB => "DSB",
    }
}

fn c_override_str(v: Option<f64>) -> String {
    match v {
        Some(x) => format!("{x:.4}"),
        None => "default".to_string(),
    }
}

// ── Instance loading ─────────────────────────────────────────────

fn load_instance(name: &str) -> PortfolioInstance {
    let p_path = Path::new("benchmarks/portfolio").join(format!("{name}.txt"));
    let s_path = Path::new("benchmarks/portfolio_scaled").join(format!("{name}.txt"));

    if p_path.exists() {
        PortfolioInstance::from_file(&p_path)
            .unwrap_or_else(|e| panic!("Failed to load {}: {e}", p_path.display()))
    } else if s_path.exists() {
        PortfolioInstance::from_file(&s_path)
            .unwrap_or_else(|e| panic!("Failed to load {}: {e}", s_path.display()))
    } else {
        panic!("Benchmark {name} not found in benchmarks/portfolio/ or benchmarks/portfolio_scaled/");
    }
}

// ── Summary aggregation ──────────────────────────────────────────

#[derive(Default)]
struct GroupStats {
    count: usize,
    n_feasible: usize,
    energies: Vec<f64>,
    h_j_ratio: f64,
}

// ── Core sweep ───────────────────────────────────────────────────

fn run_sweep(config: &SweepConfig) {
    // CSV header to stdout
    println!(
        "instance,N,Ns,penalty_scaling,normalization,h_balance,c2_override,c3_override,\
         c2_eff,c3_eff,dt,n_iter,solver,seed,energy,n_selected,is_feasible,\
         delta_deviation,wall_time_us,h_max,J_max,h_J_ratio"
    );

    let total_configs = config.total_configs();
    let mut config_idx = 0usize;

    // For summary table
    let mut summary: HashMap<String, GroupStats> = HashMap::new();

    for inst_name in &config.instances {
        let inst = load_instance(inst_name);

        for &ps in &config.penalty_scalings {
            for &norm in &config.normalizations {
                for &c2_ov in &config.c2_overrides {
                    for &c3_ov in &config.c3_overrides {
                        let solve_config = SolveConfig {
                            penalty_scaling: ps,
                            normalization: norm,
                            c1_override: None,
                            c2_override: c2_ov,
                            c3_override: c3_ov,
                        };

                        let (ising, diag) = inst.to_ising_with_config(&solve_config);

                        for &dt in &config.dts {
                            for &n_iter in &config.n_iters {
                                for &variant in &config.variants {
                                    config_idx += 1;
                                    eprint!(
                                        "\r  [{config_idx}/{total_configs}] {inst_name} N={} ps={} norm={} hb={:.0} c2={} c3={} dt={dt} i={n_iter} {}    ",
                                        inst.n, ps_str(ps), norm_str(norm), h_balance_val(norm),
                                        c_override_str(c2_ov), c_override_str(c3_ov), variant_str(variant),
                                    );

                                    let seeds: Vec<u64> = (0..config.n_seeds).collect();

                                    let start = Instant::now();
                                    let results = solve_multi_seed_parallel::<f32>(
                                        &ising.j, &ising.h, ising.n,
                                        variant, n_iter, dt, &seeds,
                                    );
                                    let total_us = start.elapsed().as_micros() as f64;
                                    let per_seed_us = total_us / seeds.len() as f64;

                                    // Summary key
                                    let summary_key = format!(
                                        "{},{},{},{},{:.0}",
                                        inst_name, ps_str(ps), norm_str(norm),
                                        h_balance_val(norm), n_iter,
                                    );

                                    for (seed, spins, _x_final) in &results {
                                        let binary = portfolio::decode_spins_f32(spins);
                                        let energy = inst.evaluate_qubo_with_config(&binary, &solve_config);
                                        let (card_ok, n_sel, delta_ok, delta_dev) =
                                            inst.check_feasibility(&binary);
                                        let is_feasible = card_ok && delta_ok;

                                        // CSV row
                                        println!(
                                            "{},{},{},{},{},{:.1},{},{},{:.6},{:.6},{},{},{},{},{:.6},{},{},{},{:.0},{:.4},{:.4},{:.2}",
                                            inst_name, inst.n, inst.n_select,
                                            ps_str(ps), norm_str(norm), h_balance_val(norm),
                                            c_override_str(c2_ov), c_override_str(c3_ov),
                                            diag.c2_eff, diag.c3_eff,
                                            dt, n_iter, variant_str(variant), seed,
                                            energy, n_sel, is_feasible, delta_dev,
                                            per_seed_us,
                                            diag.h_max, diag.j_max, diag.h_j_ratio,
                                        );

                                        // Accumulate summary
                                        let entry = summary.entry(summary_key.clone()).or_default();
                                        entry.count += 1;
                                        if is_feasible { entry.n_feasible += 1; }
                                        entry.energies.push(energy);
                                        entry.h_j_ratio = diag.h_j_ratio;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    eprintln!("\r  Done. {} total rows.                                              ", config_idx * config.n_seeds as usize);

    // ── Summary table ────────────────────────────────────────────
    eprintln!();
    eprintln!("=== Summary (grouped by instance + config) ===");
    eprintln!();
    eprintln!(
        "  {:>8} {:>7} {:>7} {:>4} {:>7} {:>7} {:>10} {:>10} {:>7}",
        "Instance", "Penalty", "Norm", "hBal", "n_iter", "h/J", "Best_E", "Mean_E", "Feas%",
    );
    eprintln!("  {}", "─".repeat(80));

    let mut keys: Vec<&String> = summary.keys().collect();
    keys.sort();

    for key in keys {
        let stats = &summary[key];
        let parts: Vec<&str> = key.split(',').collect();

        let best = stats.energies.iter().cloned().fold(f64::INFINITY, f64::min);
        let mean = stats.energies.iter().sum::<f64>() / stats.energies.len() as f64;
        let feas_pct = stats.n_feasible as f64 / stats.count as f64 * 100.0;

        eprintln!(
            "  {:>8} {:>7} {:>7} {:>4} {:>7} {:>7.1} {:>10.2} {:>10.2} {:>6.0}%",
            parts[0], parts[1], parts[2], parts[3], parts[4],
            stats.h_j_ratio, best, mean, feas_pct,
        );
    }
    eprintln!();
}

// ── Benchmark generation ─────────────────────────────────────────

fn generate_benchmarks() {
    let configs: &[(&str, usize, usize, u64, &str)] = &[
        // (name, N, Ns, seed, directory)
        // Large P-series (Ns=4, stress-test for penalty scaling)
        ("P2048", 2048, 4, 900, "benchmarks/portfolio"),
        // Scaled S-series (Ns=N/4, bounded h/J)
        ("S1024", 1024, 256, 1700, "benchmarks/portfolio_scaled"),
        ("S2048", 2048, 512, 1800, "benchmarks/portfolio_scaled"),
    ];

    let c1 = 1.0;
    let c2 = 2.0;
    let c3 = 2.0;

    for &(name, n, ns, seed, dir) in configs {
        let dir_path = Path::new(dir);
        let file_path = dir_path.join(format!("{name}.txt"));

        if file_path.exists() {
            eprintln!("  {name}: already exists at {}, skipping", file_path.display());
            continue;
        }

        eprint!("  {name}: N={n}, Ns={ns}, seed={seed} ... ");
        std::fs::create_dir_all(dir_path).unwrap();
        let inst = PortfolioInstance::generate(n, ns, seed, c1, c2, c3);
        inst.write_to_file(&file_path).unwrap();
        eprintln!("wrote {}", file_path.display());
    }
}

// ── Main ─────────────────────────────────────────────────────────

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let preset = args.get(1).map(|s| s.as_str()).unwrap_or("quick");

    match preset {
        "generate" => {
            eprintln!("sb_sweep -- generating missing benchmark instances");
            generate_benchmarks();
            return;
        }
        _ => {}
    }

    let config = match preset {
        "quick" => preset_quick(),
        "full" => preset_full(),
        "c2" | "c2_sweep" => preset_c2_sweep(),
        "large" => preset_large(),
        other => {
            eprintln!("Unknown preset: {other}");
            eprintln!("Available: quick, full, c2_sweep, large, generate");
            std::process::exit(1);
        }
    };

    eprintln!("sb_sweep -- preset={preset}");
    eprintln!("  instances: {:?}", config.instances);
    eprintln!(
        "  configs: {} x {} seeds = {} total runs",
        config.total_configs(),
        config.n_seeds,
        config.total_configs() * config.n_seeds as usize,
    );
    eprintln!();

    let start = Instant::now();
    run_sweep(&config);
    let elapsed = start.elapsed();
    eprintln!("Total sweep time: {:.1}s", elapsed.as_secs_f64());
}
