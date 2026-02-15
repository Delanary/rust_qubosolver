//! Stable paired A/B benchmark for dense mat-vec kernels.
//!
//! Interleaves sgemv / sgemm / simd rounds to cancel thermal drift,
//! pins to P-cores via QoS, and reports paired ratios with statistics.
//!
//! Build:  cargo build --release --bin bench_hwc --no-default-features
//! Run:    ./target/release/bench_hwc [N] [K] [rounds]
//!         N      = matrix dimension (default 800)
//!         K      = iterations per kernel per round (default 500)
//!         rounds = number of A/B rounds (default 200)

use std::hint::black_box;
use std::time::Instant;

use _core::accelerate::{matvec_f32_sgemm, matvec_f32_sgemv, matvec_f32_simd};
use _core::sb_solver::update_bsb_neon_f32;

// ── P-core pinning (macOS aarch64) ─────────────────────────────────

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn pin_to_pcore() {
    extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
    }
    const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
    unsafe {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn pin_to_pcore() {}

// ── Statistics helpers ─────────────────────────────────────────────

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = p * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    if lo == hi {
        sorted[lo]
    } else {
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

fn print_stats(label: &str, samples_us: &[f64]) {
    let mut sorted: Vec<f64> = samples_us.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let median = percentile(&sorted, 0.50);
    let p5 = percentile(&sorted, 0.05);
    let p25 = percentile(&sorted, 0.25);
    let p75 = percentile(&sorted, 0.75);
    let p95 = percentile(&sorted, 0.95);
    let min = sorted[0];
    let max = sorted[sorted.len() - 1];

    let mean: f64 = samples_us.iter().sum::<f64>() / samples_us.len() as f64;
    let variance: f64 =
        samples_us.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / samples_us.len() as f64;
    let cov = variance.sqrt() / mean * 100.0;

    eprintln!(
        "{label:<24}  median={median:>8.2}us  IQR=[{p25:.2}, {p75:.2}]  \
         p5={p5:.2}  p95={p95:.2}  min={min:.2}  max={max:.2}  CoV={cov:.1}%"
    );
}

fn print_ratio_stats(label: &str, ratios: &[f64]) {
    let mut sorted: Vec<f64> = ratios.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let median = percentile(&sorted, 0.50);
    let p5 = percentile(&sorted, 0.05);
    let p25 = percentile(&sorted, 0.25);
    let p75 = percentile(&sorted, 0.75);
    let p95 = percentile(&sorted, 0.95);

    let mean: f64 = ratios.iter().sum::<f64>() / ratios.len() as f64;
    let variance: f64 =
        ratios.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / ratios.len() as f64;
    let cov = variance.sqrt() / mean * 100.0;

    eprintln!(
        "{label:<24}  median={median:.4}  IQR=[{p25:.4}, {p75:.4}]  \
         p5={p5:.4}  p95={p95:.4}  CoV={cov:.1}%"
    );
}

// ── Main ───────────────────────────────────────────────────────────

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(800);
    let k: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(500);
    let rounds: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(200);

    pin_to_pcore();

    // Deterministic pseudo-random fill
    let j: Vec<f32> = (0..n * n)
        .map(|i| {
            let h = ((i as u64).wrapping_mul(2654435761) ^ 0xdeadbeef) as f32;
            h / (u32::MAX as f32)
        })
        .collect();
    let x: Vec<f32> = (0..n)
        .map(|i| {
            let h = ((i as u64).wrapping_mul(1013904223) ^ 0xcafebabe) as f32;
            h / (u32::MAX as f32)
        })
        .collect();
    let mut y = vec![0.0f32; n];

    // Pre-fault all pages
    for v in &j {
        black_box(*v);
    }
    for v in &x {
        black_box(*v);
    }
    for v in &mut y {
        *v = 0.0;
        black_box(*v);
    }

    let flops_per_matvec = 2.0 * (n as f64) * (n as f64);

    eprintln!("=== Paired A/B Benchmark ===");
    eprintln!("N={n}, K={k} iters/round, {rounds} rounds");
    eprintln!("Matrix: {:.1} KB", (n * n * 4) as f64 / 1024.0);
    eprintln!();

    // ── Extended warmup ────────────────────────────────────────────
    eprintln!("Warming up (2000 iters each kernel)...");
    for _ in 0..2000 {
        matvec_f32_sgemv(&j, &x, &mut y, n, n);
        black_box(&y);
    }
    for _ in 0..2000 {
        matvec_f32_sgemm(&j, &x, &mut y, n, n);
        black_box(&y);
    }
    for _ in 0..2000 {
        matvec_f32_simd(&j, &x, &mut y, n, n);
        black_box(&y);
    }

    // ── Interleaved A/B rounds ─────────────────────────────────────
    let mut times_sgemv = Vec::with_capacity(rounds);
    let mut times_sgemm = Vec::with_capacity(rounds);
    let mut times_simd = Vec::with_capacity(rounds);

    for _ in 0..rounds {
        // sgemv
        let start = Instant::now();
        for _ in 0..k {
            matvec_f32_sgemv(&j, &x, &mut y, n, n);
            black_box(&y);
        }
        let t_sgemv = start.elapsed().as_secs_f64();

        // sgemm
        let start = Instant::now();
        for _ in 0..k {
            matvec_f32_sgemm(&j, &x, &mut y, n, n);
            black_box(&y);
        }
        let t_sgemm = start.elapsed().as_secs_f64();

        // simd
        let start = Instant::now();
        for _ in 0..k {
            matvec_f32_simd(&j, &x, &mut y, n, n);
            black_box(&y);
        }
        let t_simd = start.elapsed().as_secs_f64();

        times_sgemv.push(t_sgemv / k as f64 * 1e6); // us per call
        times_sgemm.push(t_sgemm / k as f64 * 1e6);
        times_simd.push(t_simd / k as f64 * 1e6);
    }

    // ── Per-kernel statistics ──────────────────────────────────────
    eprintln!("--- Per-kernel latency (us/matvec) ---");
    print_stats("sgemv", &times_sgemv);
    print_stats("sgemm", &times_sgemm);
    print_stats("simd", &times_simd);
    eprintln!();

    // GFLOP/s from median
    let median_sgemv_us = {
        let mut s = times_sgemv.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        percentile(&s, 0.5)
    };
    let median_sgemm_us = {
        let mut s = times_sgemm.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        percentile(&s, 0.5)
    };
    let median_simd_us = {
        let mut s = times_simd.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        percentile(&s, 0.5)
    };

    eprintln!("--- Throughput (from median) ---");
    eprintln!(
        "sgemv:  {:.1} GFLOP/s",
        flops_per_matvec / (median_sgemv_us * 1e-6) / 1e9
    );
    eprintln!(
        "sgemm:  {:.1} GFLOP/s",
        flops_per_matvec / (median_sgemm_us * 1e-6) / 1e9
    );
    eprintln!(
        "simd:   {:.1} GFLOP/s",
        flops_per_matvec / (median_simd_us * 1e-6) / 1e9
    );
    eprintln!();

    // ── Paired ratios ──────────────────────────────────────────────
    let ratios_sgemv_sgemm: Vec<f64> = times_sgemv
        .iter()
        .zip(times_sgemm.iter())
        .map(|(a, b)| a / b)
        .collect();

    let ratios_sgemv_simd: Vec<f64> = times_sgemv
        .iter()
        .zip(times_simd.iter())
        .map(|(a, b)| a / b)
        .collect();

    eprintln!("--- Paired ratios (>1 means first is slower) ---");
    print_ratio_stats("sgemv/sgemm", &ratios_sgemv_sgemm);
    print_ratio_stats("sgemv/simd", &ratios_sgemv_simd);
    eprintln!();

    // ── Update kernel benchmark ────────────────────────────────────
    eprintln!("--- update_bsb_neon_f32 benchmark ---");

    // Setup state vectors for the update kernel
    let mut ux: Vec<f32> = (0..n)
        .map(|i| (i as f32 / n as f32) * 2.0 - 1.0)
        .collect();
    let mut uy: Vec<f32> = (0..n)
        .map(|i| ((i as f32).sin()) * 0.1)
        .collect();
    let ujx: Vec<f32> = (0..n)
        .map(|i| ((i as f32) * 0.01).cos() * 0.5)
        .collect();
    let uh: Vec<f32> = vec![0.0f32; n];
    let dt_xi = 0.025f32;
    let pump_coeff = 0.01f32;
    let dt_delta = 0.05f32;

    // Warmup
    for _ in 0..2000 {
        update_bsb_neon_f32(&mut ux, &mut uy, &ujx, &uh, dt_xi, pump_coeff, dt_delta, n);
        black_box(&ux);
    }

    let update_rounds = rounds;
    let update_k = k * 10; // update is ~20x faster than matvec, so 10x more iters
    let mut times_update = Vec::with_capacity(update_rounds);

    for _ in 0..update_rounds {
        // Re-init to prevent saturation from making all updates trivial
        for i in 0..n {
            ux[i] = (i as f32 / n as f32) * 2.0 - 1.0;
            uy[i] = ((i as f32).sin()) * 0.1;
        }

        let start = Instant::now();
        for _ in 0..update_k {
            update_bsb_neon_f32(&mut ux, &mut uy, &ujx, &uh, dt_xi, pump_coeff, dt_delta, n);
            black_box(&ux);
        }
        let t = start.elapsed().as_secs_f64();
        times_update.push(t / update_k as f64 * 1e6);
    }

    print_stats("update_bsb_neon_f32", &times_update);
}
