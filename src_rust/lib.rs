pub mod simd_ops;
pub mod accelerate;
pub mod sb_solver;
pub mod sparse;

#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::PyDict;
#[cfg(feature = "python")]
use numpy::{PyReadonlyArray1, PyArray2};
#[cfg(feature = "python")]
use rayon::prelude::*;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod pcore_pool {
    use std::sync::OnceLock;

    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();

    extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        fn sysctlbyname(
            name: *const u8, oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize, newp: *const std::ffi::c_void, newlen: usize,
        ) -> i32;
    }

    const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;

    pub fn detect_pcore_count() -> usize {
        let name = b"hw.perflevel0.logicalcpu\0";
        let mut val: i32 = 0;
        let mut len = std::mem::size_of::<i32>();
        let ret = unsafe {
            sysctlbyname(
                name.as_ptr(), &mut val as *mut i32 as *mut _,
                &mut len, std::ptr::null(), 0,
            )
        };
        if ret == 0 && val > 0 { val as usize } else { 6 }
    }

    pub fn get_pool() -> &'static rayon::ThreadPool {
        POOL.get_or_init(|| {
            let n_pcores = detect_pcore_count();
            rayon::ThreadPoolBuilder::new()
                .num_threads(n_pcores)
                .start_handler(|_thread_idx| {
                    unsafe {
                        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
                    }
                })
                .build()
                .expect("Failed to build P-core rayon pool")
        })
    }

    pub fn build_pool(n_threads: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads)
            .start_handler(|_thread_idx| {
                unsafe {
                    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
                }
            })
            .build()
            .expect("Failed to build rayon pool")
    }
}

/// Run closure on a rayon pool with the given thread count.
/// n_threads=0 → auto-detect P-cores (macOS) or global pool (elsewhere).
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn run_on_pool<F, R>(n_threads: usize, f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    if n_threads == 0 {
        pcore_pool::get_pool().install(f)
    } else {
        let pool = pcore_pool::build_pool(n_threads);
        pool.install(f)
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn run_on_pool<F, R>(n_threads: usize, f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    if n_threads == 0 {
        f()
    } else {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads)
            .build()
            .expect("Failed to build rayon pool");
        pool.install(f)
    }
}

#[cfg(feature = "python")]
fn build_sparse_matrices(
    indptr: &[i32], indices: &[i32], data: &[f64], n: usize,
) -> (sparse::CsrMatrix<f32>, sparse::SellCMatrix) {
    let row_ptr: Vec<u32> = indptr.iter().map(|&v| v as u32).collect();
    let col_idx: Vec<u32> = indices.iter().map(|&v| v as u32).collect();
    let values: Vec<f32> = data.iter().map(|&v| v as f32).collect();
    let csr = sparse::CsrMatrix::from_raw(n, n, row_ptr, col_idx, values);
    let sell = sparse::SellCMatrix::from_csr(&csr);
    (csr, sell)
}

#[cfg(feature = "python")]
fn compute_xi(xi: Option<f64>, data: &[f64], n: usize) -> f64 {
    xi.unwrap_or_else(|| sb_solver::compute_xi_sparse(data, n))
}

#[cfg(feature = "python")]
fn timing_stats(py: Python<'_>, samples: Vec<f64>, n_iter: usize) -> PyResult<Py<PyDict>> {
    let mut sorted = samples.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let len = sorted.len();
    let median_ms = if len % 2 == 0 {
        (sorted[len / 2 - 1] + sorted[len / 2]) / 2.0
    } else {
        sorted[len / 2]
    };
    let min_ms = sorted[0];
    let max_ms = sorted[len - 1];
    let mean_ms: f64 = samples.iter().sum::<f64>() / len as f64;
    let variance: f64 = samples.iter()
        .map(|x| (x - mean_ms).powi(2))
        .sum::<f64>() / len as f64;
    let std_ms = variance.sqrt();
    let throughput_iter_per_sec = if median_ms > 0.0 {
        (n_iter as f64) / (median_ms / 1000.0)
    } else {
        0.0
    };

    let dict = PyDict::new(py);
    dict.set_item("median_ms", median_ms)?;
    dict.set_item("min_ms", min_ms)?;
    dict.set_item("max_ms", max_ms)?;
    dict.set_item("mean_ms", mean_ms)?;
    dict.set_item("std_ms", std_ms)?;
    dict.set_item("samples_ms", samples)?;
    dict.set_item("throughput_iter_per_sec", throughput_iter_per_sec)?;

    Ok(dict.into())
}

#[cfg(feature = "python")]
fn parse_variant(variant: &str) -> PyResult<sb_solver::SBVariant> {
    match variant {
        "BSB" | "bsb" => Ok(sb_solver::SBVariant::BSB),
        "DSB" | "dsb" => Ok(sb_solver::SBVariant::DSB),
        other => Err(pyo3::exceptions::PyValueError::new_err(
            format!("Unknown variant: {other}. Use 'BSB' or 'DSB'.")
        )),
    }
}

#[cfg(feature = "python")]
fn collect_results(
    py: Python<'_>,
    results: Vec<(Vec<f32>, Vec<f32>)>,
    _n: usize,
) -> PyResult<(Py<PyArray2<f32>>, Py<PyArray2<f32>>)> {
    let mut spins_vecs: Vec<Vec<f32>> = Vec::with_capacity(results.len());
    let mut x_vecs: Vec<Vec<f32>> = Vec::with_capacity(results.len());
    for (spins, x_final) in results {
        spins_vecs.push(spins);
        x_vecs.push(x_final);
    }

    let spins_arr = PyArray2::from_vec2(py, &spins_vecs)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{e}")))?;
    let x_arr = PyArray2::from_vec2(py, &x_vecs)
        .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{e}")))?;

    Ok((spins_arr.into(), x_arr.into()))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (j_flat, h, n, variant, n_iter, dt, seeds, delta=1.0, xi=None, n_threads=0))]
fn sb_solve(
    py: Python<'_>,
    j_flat: PyReadonlyArray1<f64>,
    h: PyReadonlyArray1<f64>,
    n: usize,
    variant: &str,
    n_iter: usize,
    dt: f64,
    seeds: PyReadonlyArray1<u64>,
    delta: f64,
    xi: Option<f64>,
    n_threads: usize,
) -> PyResult<(Py<PyArray2<f32>>, Py<PyArray2<f32>>)> {
    let j_slice = j_flat.as_slice()?;
    let h_slice = h.as_slice()?;
    let seeds_slice = seeds.as_slice()?;
    let sb_variant = parse_variant(variant)?;
    let xi_val = xi.unwrap_or_else(|| sb_solver::compute_xi_dense(j_slice, n));

    let results: Vec<(Vec<f32>, Vec<f32>)> = py.allow_threads(|| {
        run_on_pool(n_threads, || {
            seeds_slice.par_iter().map(|&seed| {
                let config = sb_solver::SBConfig {
                    variant: sb_variant, n_iter, dt, delta, xi: xi_val, seed,
                };
                let mut state = sb_solver::SBState::<f32>::new(h_slice, n, config);
                let j_f32: Vec<f32> = j_slice.iter().map(|&v| v as f32).collect();
                let mut provider = sb_solver::DenseOwnedProvider { j_flat: j_f32 };
                let result = sb_solver::solve_loop(&mut provider, &mut state, None);
                (result.spins, result.x_final)
            }).collect()
        })
    });

    collect_results(py, results, n)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (j_flat, h, n, variant, n_iter, dt, seeds, delta=1.0, xi=None, n_threads=0))]
fn sb_solve_shared(
    py: Python<'_>,
    j_flat: PyReadonlyArray1<f64>,
    h: PyReadonlyArray1<f64>,
    n: usize,
    variant: &str,
    n_iter: usize,
    dt: f64,
    seeds: PyReadonlyArray1<u64>,
    delta: f64,
    xi: Option<f64>,
    n_threads: usize,
) -> PyResult<(Py<PyArray2<f32>>, Py<PyArray2<f32>>)> {
    let j_slice = j_flat.as_slice()?;
    let h_slice = h.as_slice()?;
    let seeds_slice = seeds.as_slice()?;
    let sb_variant = parse_variant(variant)?;
    let xi_val = xi.unwrap_or_else(|| sb_solver::compute_xi_dense(j_slice, n));

    let j_f32: Vec<f32> = j_slice.iter().map(|&v| v as f32).collect();

    let results: Vec<(Vec<f32>, Vec<f32>)> = py.allow_threads(|| {
        run_on_pool(n_threads, || {
            seeds_slice.par_iter().map(|&seed| {
                let config = sb_solver::SBConfig {
                    variant: sb_variant, n_iter, dt, delta, xi: xi_val, seed,
                };
                let mut state = sb_solver::SBState::<f32>::new(h_slice, n, config);
                let mut provider = sb_solver::DenseBorrowedProvider { j_flat: &j_f32 };
                let result = sb_solver::solve_loop(&mut provider, &mut state, None);
                (result.spins, result.x_final)
            }).collect()
        })
    });

    collect_results(py, results, n)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (indptr, indices, data, h, n, variant, n_iter, dt, seeds, delta=1.0, xi=None, local_search=0, n_threads=0))]
fn sb_solve_sparse(
    py: Python<'_>,
    indptr: PyReadonlyArray1<i32>,
    indices: PyReadonlyArray1<i32>,
    data: PyReadonlyArray1<f64>,
    h: PyReadonlyArray1<f64>,
    n: usize,
    variant: &str,
    n_iter: usize,
    dt: f64,
    seeds: PyReadonlyArray1<u64>,
    delta: f64,
    xi: Option<f64>,
    local_search: usize,
    n_threads: usize,
) -> PyResult<(Py<PyArray2<f32>>, Py<PyArray2<f32>>)> {
    let h_slice = h.as_slice()?;
    let seeds_slice = seeds.as_slice()?;
    let sb_variant = parse_variant(variant)?;

    let indptr_slice = indptr.as_slice()?;
    let indices_slice = indices.as_slice()?;
    let data_slice = data.as_slice()?;

    let (csr, sell) = build_sparse_matrices(indptr_slice, indices_slice, data_slice, n);
    let xi_val = compute_xi(xi, data_slice, n);

    let results: Vec<(Vec<f32>, Vec<f32>)> = py.allow_threads(|| {
        run_on_pool(n_threads, || {
            seeds_slice.par_iter().map(|&seed| {
                let config = sb_solver::SBConfig {
                    variant: sb_variant, n_iter, dt, delta, xi: xi_val, seed,
                };
                let mut state = sb_solver::SBState::<f32>::new(h_slice, n, config);
                let mut provider = sb_solver::SellCProvider::new(&sell, &csr);
                let result = sb_solver::solve_loop(&mut provider, &mut state, None);

                let mut spins = result.spins;
                if local_search > 0 {
                    sb_solver::local_search_1opt_sparse(&csr, &mut spins, local_search);
                }
                (spins, result.x_final)
            }).collect()
        })
    });

    collect_results(py, results, n)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (indptr, indices, data, h, n, variant, n_iter, dt, n_runs=100, delta=1.0, xi=None, n_threads=0))]
fn sb_microbench(
    py: Python<'_>,
    indptr: PyReadonlyArray1<i32>,
    indices: PyReadonlyArray1<i32>,
    data: PyReadonlyArray1<f64>,
    h: PyReadonlyArray1<f64>,
    n: usize,
    variant: &str,
    n_iter: usize,
    dt: f64,
    n_runs: usize,
    delta: f64,
    xi: Option<f64>,
    n_threads: usize,
) -> PyResult<Py<PyDict>> {
    use std::time::Instant;

    let h_slice = h.as_slice()?;
    let sb_variant = parse_variant(variant)?;

    let indptr_slice = indptr.as_slice()?;
    let indices_slice = indices.as_slice()?;
    let data_slice = data.as_slice()?;

    let (csr, sell) = build_sparse_matrices(indptr_slice, indices_slice, data_slice, n);
    let xi_val = compute_xi(xi, data_slice, n);

    let seed = 42u64;

    let samples: Vec<f64> = py.allow_threads(|| {
        run_on_pool(n_threads, || {
            // Warmup
            {
                let config = sb_solver::SBConfig {
                    variant: sb_variant, n_iter, dt, delta, xi: xi_val, seed,
                };
                let mut state = sb_solver::SBState::<f32>::new(h_slice, n, config);
                let mut provider = sb_solver::SellCProvider::new(&sell, &csr);
                sb_solver::solve_loop(&mut provider, &mut state, None);
            }

            (0..n_runs).map(|_| {
                let config = sb_solver::SBConfig {
                    variant: sb_variant, n_iter, dt, delta, xi: xi_val, seed,
                };
                let mut state = sb_solver::SBState::<f32>::new(h_slice, n, config);
                let mut provider = sb_solver::SellCProvider::new(&sell, &csr);
                let start = Instant::now();
                sb_solver::solve_loop(&mut provider, &mut state, None);
                start.elapsed().as_secs_f64() * 1000.0
            }).collect()
        })
    });

    timing_stats(py, samples, n_iter)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (indptr, indices, data, n, n_runs=1000, kernel="scalar", n_threads=0))]
fn sb_bench_spmv(
    py: Python<'_>,
    indptr: PyReadonlyArray1<i32>,
    indices: PyReadonlyArray1<i32>,
    data: PyReadonlyArray1<f64>,
    n: usize,
    n_runs: usize,
    kernel: &str,
    n_threads: usize,
) -> PyResult<Py<PyDict>> {
    let indptr_slice = indptr.as_slice()?;
    let indices_slice = indices.as_slice()?;
    let data_slice = data.as_slice()?;

    let row_ptr: Vec<u32> = indptr_slice.iter().map(|&v| v as u32).collect();
    let col_idx: Vec<u32> = indices_slice.iter().map(|&v| v as u32).collect();
    let values: Vec<f32> = data_slice.iter().map(|&v| v as f32).collect();
    let csr = sparse::CsrMatrix::from_raw(n, n, row_ptr, col_idx, values);

    let x_f32: Vec<f32> = (0..n).map(|i| {
        let h = ((i as u64).wrapping_mul(1013904223) ^ 0xcafebabe) as f32;
        h / (u32::MAX as f32)
    }).collect();
    let mut y_f32 = vec![0.0f32; n];

    let total_secs: f64 = py.allow_threads(|| {
        run_on_pool(n_threads, || {
            use std::time::Instant;

            for _ in 0..10 {
                match kernel {
                    "neon" => {
                        #[cfg(target_arch = "aarch64")]
                        sparse::spmv_neon_f32(&csr, &x_f32, &mut y_f32);
                        #[cfg(not(target_arch = "aarch64"))]
                        sparse::spmv_scalar(&csr, &x_f32, &mut y_f32);
                    }
                    _ => sparse::spmv_scalar(&csr, &x_f32, &mut y_f32),
                }
                std::hint::black_box(&y_f32);
            }

            let start = Instant::now();
            for _ in 0..n_runs {
                match kernel {
                    "neon" => {
                        #[cfg(target_arch = "aarch64")]
                        sparse::spmv_neon_f32(&csr, &x_f32, &mut y_f32);
                        #[cfg(not(target_arch = "aarch64"))]
                        sparse::spmv_scalar(&csr, &x_f32, &mut y_f32);
                    }
                    _ => sparse::spmv_scalar(&csr, &x_f32, &mut y_f32),
                }
                std::hint::black_box(&y_f32);
            }
            start.elapsed().as_secs_f64()
        })
    });

    let nnz = csr.nnz();
    let per_spmv_us = (total_secs / n_runs as f64) * 1e6;
    let flops_per_spmv = 2.0 * nnz as f64;
    let gflops = (flops_per_spmv * n_runs as f64) / total_secs / 1e9;

    let dict = PyDict::new(py);
    dict.set_item("total_secs", total_secs)?;
    dict.set_item("per_spmv_us", per_spmv_us)?;
    dict.set_item("gflops", gflops)?;
    dict.set_item("n", n)?;
    dict.set_item("nnz", nnz)?;
    dict.set_item("density", csr.density())?;
    dict.set_item("n_runs", n_runs)?;
    dict.set_item("kernel", kernel)?;

    Ok(dict.into())
}

/// Core heterogeneous solver loop: adaptive dt/n_iter, shared best-energy CAS,
/// lock-in mechanism, timeout. Parameterized by `run_one` closure that handles
/// matrix format–specific provider creation, solve_loop, local search, and energy.
///
/// `run_one(n_iter, dt, seed, &cancel) -> (spins, energy)`
fn heterogeneous_core<F>(
    dt: f64,
    task_n_iters: &[u64],
    task_seeds: &[u64],
    timeout_secs: f64,
    n_threads: usize,
    target_energy: f64,
    verbose: bool,
    n: usize,
    run_one: F,
) -> (f64, Vec<f32>, i64, f64)
where
    F: Fn(usize, f64, u64, &std::sync::atomic::AtomicBool) -> (Vec<f32>, f64) + Sync,
{
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::Instant;

    let n_tasks = task_n_iters.len();
    let has_target = !target_energy.is_nan();

    let cancel = AtomicBool::new(false);
    let best_energy_bits = AtomicU64::new(f64::INFINITY.to_bits());
    let best_dt_bits = AtomicU64::new(dt.to_bits());
    let best_n_iter_shared = AtomicU64::new(0);
    let timeout = std::time::Duration::from_secs_f64(timeout_secs);

    let (results, elapsed) = std::thread::scope(|scope| {
        let cancel_ref = &cancel;

        scope.spawn(move || {
            let start = Instant::now();
            let tick = std::time::Duration::from_millis(1);
            while start.elapsed() < timeout {
                if cancel_ref.load(Ordering::Relaxed) { return; }
                std::thread::sleep(tick);
            }
            cancel_ref.store(true, Ordering::Relaxed);
        });

        let start = Instant::now();

        let results: Vec<(f64, Vec<f32>, u64)> = run_on_pool(n_threads, || {
            (0..n_tasks).into_par_iter().map(|task_idx| {
                let base_n_iter = task_n_iters[task_idx] as usize;
                let base_seed = task_seeds[task_idx];

                let t = if n_tasks > 1 {
                    task_idx as f64 / (n_tasks - 1) as f64
                } else {
                    0.5
                };
                let dt_init = dt * (0.5_f64 * (2.0_f64 / 0.5_f64).powf(t));
                let init_n_iter = (base_n_iter as f64
                    * (0.25_f64 * (4.0_f64 / 0.25_f64).powf(t)))
                    as usize;
                let init_n_iter = init_n_iter.max(200);
                let mut n_iter = init_n_iter;
                let min_n_iter = (base_n_iter / 8).max(200);
                let max_n_iter = base_n_iter * 64;
                let mut cur_dt = dt_init;
                let dt_min = dt * 0.2;
                let dt_max = dt * 4.0;
                let ln_dt_min = dt_min.ln();
                let ln_dt_max = dt_max.ln();
                let mut rng_state = base_seed.wrapping_add(0xdeadbeef);

                let mut local_best_energy = f64::INFINITY;
                let mut local_best_spins: Vec<f32> = Vec::new();
                let mut seeds_done = 0u64;
                let mut no_improve = 0u32;
                let mut consec_improve = 0u32;
                const PLATEAU_K: u32 = 8;
                const FAST_K: u32 = 3;
                const STABLE_K: u32 = 3;

                let mut last_seen_dt = dt_init;
                let mut last_seen_n_iter = init_n_iter as u64;
                let mut dt_stable_count = 0u32;
                let mut n_iter_stable_count = 0u32;
                let mut locked_in = false;

                let mut r = 0u64;
                loop {
                    if cancel.load(Ordering::Relaxed) { break; }

                    let seed = base_seed + r;
                    let (spins, energy) = run_one(n_iter, cur_dt, seed, &cancel);
                    seeds_done += 1;
                    r += 1;

                    if energy < local_best_energy {
                        local_best_energy = energy;
                        local_best_spins = spins;
                        no_improve = 0;
                        consec_improve += 1;
                        if consec_improve >= FAST_K {
                            if n_iter > min_n_iter {
                                n_iter = (n_iter / 2).max(min_n_iter);
                            }
                            consec_improve = 0;
                        }
                    } else {
                        no_improve += 1;
                        consec_improve = 0;
                        if no_improve >= PLATEAU_K {
                            let shared_dt = f64::from_bits(
                                best_dt_bits.load(Ordering::Relaxed)
                            );

                            let shared_n_iter = best_n_iter_shared.load(Ordering::Relaxed) as usize;

                            let dt_moved = ((shared_dt - last_seen_dt) / last_seen_dt).abs();
                            last_seen_dt = shared_dt;
                            if dt_moved < 0.05 {
                                dt_stable_count += 1;
                            } else {
                                dt_stable_count = 0;
                            }

                            let ni_moved = if shared_n_iter > 0 && last_seen_n_iter > 0 {
                                ((shared_n_iter as f64 - last_seen_n_iter as f64) / last_seen_n_iter as f64).abs()
                            } else {
                                1.0
                            };
                            last_seen_n_iter = shared_n_iter as u64;
                            if ni_moved < 0.1 {
                                n_iter_stable_count += 1;
                            } else {
                                n_iter_stable_count = 0;
                            }

                            let was_locked = locked_in;
                            locked_in = dt_stable_count >= STABLE_K && n_iter_stable_count >= STABLE_K;
                            if locked_in && !was_locked && verbose {
                                eprintln!(
                                    "[core {task_idx}] LOCK-IN at seed {seeds_done}, dt={cur_dt:.4}, n_iter={n_iter}, shared_dt={shared_dt:.4}, shared_n_iter={shared_n_iter}"
                                );
                            }
                            if !locked_in && was_locked && verbose {
                                eprintln!(
                                    "[core {task_idx}] UNLOCK at seed {seeds_done}"
                                );
                            }

                            if locked_in {
                                cur_dt = shared_dt.clamp(dt_min, dt_max);
                                if shared_n_iter > 0 {
                                    n_iter = shared_n_iter.clamp(min_n_iter, max_n_iter);
                                }
                            } else {
                                let dt_diff = ((shared_dt - cur_dt) / cur_dt).abs();
                                if dt_diff > 0.15 {
                                    if verbose {
                                        eprintln!(
                                            "[core {task_idx}] ADOPT dt {cur_dt:.4} -> {shared_dt:.4} at seed {seeds_done}"
                                        );
                                    }
                                    cur_dt = shared_dt.clamp(dt_min, dt_max);
                                } else {
                                    rng_state ^= rng_state << 13;
                                    rng_state ^= rng_state >> 7;
                                    rng_state ^= rng_state << 17;
                                    let u = (rng_state as f64) / (u64::MAX as f64);
                                    cur_dt = (ln_dt_min + u * (ln_dt_max - ln_dt_min)).exp();
                                }
                                if shared_n_iter > 0 {
                                    let ni_diff = ((shared_n_iter as f64 - n_iter as f64) / n_iter as f64).abs();
                                    if ni_diff > 0.3 {
                                        if verbose {
                                            eprintln!(
                                                "[core {task_idx}] ADOPT n_iter {n_iter} -> {shared_n_iter} at seed {seeds_done}"
                                            );
                                        }
                                        n_iter = shared_n_iter.clamp(min_n_iter, max_n_iter);
                                    } else if n_iter < max_n_iter {
                                        n_iter = (n_iter * 3 / 2).min(max_n_iter);
                                    }
                                } else if n_iter < max_n_iter {
                                    n_iter = (n_iter * 3 / 2).min(max_n_iter);
                                }
                            }
                            no_improve = 0;
                        }
                    }

                    let energy_bits = energy.to_bits();
                    let mut current = best_energy_bits.load(Ordering::Relaxed);
                    loop {
                        let current_energy = f64::from_bits(current);
                        if energy >= current_energy { break; }
                        match best_energy_bits.compare_exchange_weak(
                            current, energy_bits,
                            Ordering::Relaxed, Ordering::Relaxed,
                        ) {
                            Ok(_) => {
                                best_dt_bits.store(cur_dt.to_bits(), Ordering::Relaxed);
                                best_n_iter_shared.store(n_iter as u64, Ordering::Relaxed);
                                if verbose {
                                    eprintln!(
                                        "[core {task_idx}] NEW BEST energy={energy:.2} dt={cur_dt:.4} n_iter={n_iter} seed={seeds_done}{locked}",
                                        locked = if locked_in { " LOCKED" } else { "" },
                                    );
                                }
                                break;
                            }
                            Err(prev) => current = prev,
                        }
                    }

                    if has_target {
                        let global_best = f64::from_bits(
                            best_energy_bits.load(Ordering::Relaxed)
                        );
                        if global_best <= target_energy {
                            cancel.store(true, Ordering::Relaxed);
                            break;
                        }
                    }
                }

                (local_best_energy, local_best_spins, seeds_done)
            }).collect()
        });

        let elapsed = start.elapsed().as_secs_f64();
        cancel.store(true, Ordering::Relaxed);
        (results, elapsed)
    });

    let mut best_energy = f64::INFINITY;
    let mut best_spins: Vec<f32> = vec![0.0; n];
    let mut total = 0u64;
    for (energy, spins, seeds_done) in results {
        total += seeds_done;
        if energy < best_energy && !spins.is_empty() {
            best_energy = energy;
            best_spins = spins;
        }
    }

    (best_energy, best_spins, total as i64, elapsed)
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (
    indptr, indices, data, h, n, variant, dt,
    task_n_iters, task_seeds, task_restarts,
    timeout_secs,
    delta=1.0, xi=None, local_search=0, n_threads=0, target_energy=f64::NAN, verbose=false
))]
fn sb_solve_heterogeneous(
    py: Python<'_>,
    indptr: PyReadonlyArray1<i32>,
    indices: PyReadonlyArray1<i32>,
    data: PyReadonlyArray1<f64>,
    h: PyReadonlyArray1<f64>,
    n: usize,
    variant: &str,
    dt: f64,
    task_n_iters: PyReadonlyArray1<u64>,
    task_seeds: PyReadonlyArray1<u64>,
    #[allow(unused)] task_restarts: PyReadonlyArray1<u64>,
    timeout_secs: f64,
    delta: f64,
    xi: Option<f64>,
    local_search: usize,
    n_threads: usize,
    target_energy: f64,
    verbose: bool,
) -> PyResult<(f64, Py<numpy::PyArray1<f32>>, i64, f64)> {
    let h_slice = h.as_slice()?;
    let sb_variant = parse_variant(variant)?;

    let n_iters_vec: Vec<u64> = task_n_iters.as_slice()?.to_vec();
    let seeds_vec: Vec<u64> = task_seeds.as_slice()?.to_vec();

    let indptr_slice = indptr.as_slice()?;
    let indices_slice = indices.as_slice()?;
    let data_slice = data.as_slice()?;

    let (csr, sell) = build_sparse_matrices(indptr_slice, indices_slice, data_slice, n);
    let xi_val = compute_xi(xi, data_slice, n);
    let h_f32: Vec<f32> = h_slice.iter().map(|&v| v as f32).collect();

    let (best_energy_final, best_spins_final, total_seeds, elapsed) = py.allow_threads(|| {
        heterogeneous_core(
            dt, &n_iters_vec, &seeds_vec,
            timeout_secs, n_threads, target_energy, verbose, n,
            |ni, cur_dt, seed, cancel| {
                let config = sb_solver::SBConfig {
                    variant: sb_variant, n_iter: ni, dt: cur_dt, delta, xi: xi_val, seed,
                };
                let mut state = sb_solver::SBState::<f32>::new(h_slice, n, config);
                let mut provider = sb_solver::SellCProvider::new(&sell, &csr);
                let result = sb_solver::solve_loop(&mut provider, &mut state, Some(cancel));

                let mut spins = result.spins;
                if local_search > 0 && !cancel.load(std::sync::atomic::Ordering::Relaxed) {
                    sb_solver::local_search_sparse(&csr, &mut spins, &h_f32, local_search);
                }
                let energy = sb_solver::ising_energy_sparse(&csr, &spins, &h_f32);
                (spins, energy)
            },
        )
    });

    let spins_arr = numpy::PyArray1::from_vec(py, best_spins_final);
    Ok((best_energy_final, spins_arr.into(), total_seeds, elapsed))
}

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (
    j_flat, h, n, variant, dt,
    task_n_iters, task_seeds, task_restarts,
    timeout_secs,
    delta=1.0, xi=None, local_search=0, n_threads=0, target_energy=f64::NAN, verbose=false
))]
fn sb_solve_heterogeneous_dense(
    py: Python<'_>,
    j_flat: PyReadonlyArray1<f64>,
    h: PyReadonlyArray1<f64>,
    n: usize,
    variant: &str,
    dt: f64,
    task_n_iters: PyReadonlyArray1<u64>,
    task_seeds: PyReadonlyArray1<u64>,
    #[allow(unused)] task_restarts: PyReadonlyArray1<u64>,
    timeout_secs: f64,
    delta: f64,
    xi: Option<f64>,
    local_search: usize,
    n_threads: usize,
    target_energy: f64,
    verbose: bool,
) -> PyResult<(f64, Py<numpy::PyArray1<f32>>, i64, f64)> {
    let j_slice = j_flat.as_slice()?;
    let h_slice = h.as_slice()?;
    let sb_variant = parse_variant(variant)?;

    let n_iters_vec: Vec<u64> = task_n_iters.as_slice()?.to_vec();
    let seeds_vec: Vec<u64> = task_seeds.as_slice()?.to_vec();

    let xi_val = xi.unwrap_or_else(|| sb_solver::compute_xi_dense(j_slice, n));
    let j_f32: Vec<f32> = j_slice.iter().map(|&v| v as f32).collect();
    let h_f32: Vec<f32> = h_slice.iter().map(|&v| v as f32).collect();

    let (best_energy_final, best_spins_final, total_seeds, elapsed) = py.allow_threads(|| {
        heterogeneous_core(
            dt, &n_iters_vec, &seeds_vec,
            timeout_secs, n_threads, target_energy, verbose, n,
            |ni, cur_dt, seed, cancel| {
                let config = sb_solver::SBConfig {
                    variant: sb_variant, n_iter: ni, dt: cur_dt, delta, xi: xi_val, seed,
                };
                let mut state = sb_solver::SBState::<f32>::new(h_slice, n, config);
                let mut provider = sb_solver::DenseBorrowedProvider { j_flat: &j_f32 };
                let result = sb_solver::solve_loop(&mut provider, &mut state, Some(cancel));

                let mut spins = result.spins;
                if local_search > 0 && !cancel.load(std::sync::atomic::Ordering::Relaxed) {
                    sb_solver::local_search_dense(&j_f32, &mut spins, &h_f32, n, local_search);
                }
                let energy = sb_solver::ising_energy_dense(&j_f32, &spins, &h_f32, n);
                (spins, energy)
            },
        )
    });

    let spins_arr = numpy::PyArray1::from_vec(py, best_spins_final);
    Ok((best_energy_final, spins_arr.into(), total_seeds, elapsed))
}

#[cfg(feature = "python")]
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sb_solve, m)?)?;
    m.add_function(wrap_pyfunction!(sb_solve_shared, m)?)?;
    m.add_function(wrap_pyfunction!(sb_solve_sparse, m)?)?;
    m.add_function(wrap_pyfunction!(sb_solve_heterogeneous, m)?)?;
    m.add_function(wrap_pyfunction!(sb_solve_heterogeneous_dense, m)?)?;
    m.add_function(wrap_pyfunction!(sb_microbench, m)?)?;
    m.add_function(wrap_pyfunction!(sb_bench_spmv, m)?)?;
    Ok(())
}
