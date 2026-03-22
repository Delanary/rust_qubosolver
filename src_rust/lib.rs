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

// ── P-core thread pinning via QoS (macOS aarch64) ───────────────────
//
// macOS schedules QOS_CLASS_USER_INTERACTIVE threads on P-cores (128 KB L1d,
// 24 MB shared L2). Without this, rayon threads may land on E-cores (64 KB L1d,
// 4 MB L2), causing 10-15% timing variance and lower throughput.
//
// We build a dedicated rayon thread pool limited to N_PCORES threads, each
// pinned to P-core QoS. All solver work runs on this pool.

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

    // QOS_CLASS_USER_INTERACTIVE = 0x21 (highest, maps to P-cores)
    const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;

    /// Auto-detect P-core count via sysctl hw.perflevel0.logicalcpu.
    fn detect_pcore_count() -> usize {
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

    /// Get or initialize the P-core thread pool.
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
}

/// Run a closure on the P-core pool (macOS aarch64) or on the global pool (elsewhere).
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn run_on_pcore_pool<F, R>(f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    pcore_pool::get_pool().install(f)
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn run_on_pcore_pool<F, R>(f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    f()
}

// ── Helper: compute timing statistics ────────────────────────────────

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

// ── sb_solve: original dense solver (owned J per seed) ──────────────

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (j_flat, h, n, variant, n_iter, dt, seeds, delta=1.0, xi=None, parallel=false))]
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
    parallel: bool,
) -> PyResult<(Py<PyArray2<f32>>, Py<PyArray2<f32>>)> {
    let j_slice = j_flat.as_slice()?;
    let h_slice = h.as_slice()?;
    let seeds_slice = seeds.as_slice()?;
    let sb_variant = parse_variant(variant)?;

    let results: Vec<(Vec<f32>, Vec<f32>)> = py.allow_threads(|| {
        run_on_pcore_pool(|| {
            seeds_slice.par_iter().map(|&seed| {
                let config = sb_solver::SBConfig {
                    variant: sb_variant, n_iter, dt, delta, xi, seed,
                };
                let mut solver: sb_solver::SBSolver<f32> =
                    sb_solver::SBSolver::new(j_slice, h_slice, n, config);
                let result = if parallel { solver.solve_parallel() } else { solver.solve() };
                (result.spins, result.x_final)
            }).collect()
        })
    });

    collect_results(py, results, n)
}

// ── sb_solve_shared: dense solver with shared J (borrowed, one copy) ─

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (j_flat, h, n, variant, n_iter, dt, seeds, delta=1.0, xi=None))]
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
) -> PyResult<(Py<PyArray2<f32>>, Py<PyArray2<f32>>)> {
    let j_slice = j_flat.as_slice()?;
    let h_slice = h.as_slice()?;
    let seeds_slice = seeds.as_slice()?;
    let sb_variant = parse_variant(variant)?;

    // Convert J to f32 ONCE, then share across all seeds
    let j_f32: Vec<f32> = j_slice.iter().map(|&v| v as f32).collect();

    let results: Vec<(Vec<f32>, Vec<f32>)> = py.allow_threads(|| {
        run_on_pcore_pool(|| {
            seeds_slice.par_iter().map(|&seed| {
                let config = sb_solver::SBConfig {
                    variant: sb_variant, n_iter, dt, delta, xi, seed,
                };
                let mut solver = sb_solver::SBSolverRef::new(
                    &j_f32, h_slice, n, j_slice, config,
                );
                #[cfg(target_arch = "aarch64")]
                let result = solver.solve_with_neon_update();
                #[cfg(not(target_arch = "aarch64"))]
                let result = solver.solve();
                (result.spins, result.x_final)
            }).collect()
        })
    });

    collect_results(py, results, n)
}

// ── sb_solve_sparse: CSR sparse solver ──────────────────────────────

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (indptr, indices, data, h, n, variant, n_iter, dt, seeds, delta=1.0, xi=None, local_search=0))]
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
) -> PyResult<(Py<PyArray2<f32>>, Py<PyArray2<f32>>)> {
    let h_slice = h.as_slice()?;
    let seeds_slice = seeds.as_slice()?;
    let sb_variant = parse_variant(variant)?;

    let indptr_slice = indptr.as_slice()?;
    let indices_slice = indices.as_slice()?;
    let data_slice = data.as_slice()?;

    // Build CSR matrix (f32) once
    let row_ptr: Vec<u32> = indptr_slice.iter().map(|&v| v as u32).collect();
    let col_idx: Vec<u32> = indices_slice.iter().map(|&v| v as u32).collect();
    let values: Vec<f32> = data_slice.iter().map(|&v| v as f32).collect();

    let csr = sparse::CsrMatrix::from_raw(n, n, row_ptr, col_idx, values);

    // When xi is provided, skip the expensive N×N dense allocation.
    // SBState::new only accesses j_f64 inside unwrap_or_else (when xi is None).
    let j_f64_for_xi: Vec<f64> = if xi.is_some() {
        Vec::new()
    } else {
        // Build flat dense J from CSR for xi computation
        let mut j_flat = vec![0.0f64; n * n];
        for i in 0..n {
            let start = csr.row_ptr[i] as usize;
            let end = csr.row_ptr[i + 1] as usize;
            for j in start..end {
                let col = csr.col_idx[j] as usize;
                j_flat[i * n + col] = data_slice[j];
            }
        }
        j_flat
    };

    let results: Vec<(Vec<f32>, Vec<f32>)> = py.allow_threads(|| {
        run_on_pcore_pool(|| {
            seeds_slice.par_iter().map(|&seed| {
                let config = sb_solver::SBConfig {
                    variant: sb_variant, n_iter, dt, delta, xi, seed,
                };
                let mut solver = sb_solver::SBSolverSparse::new(
                    &csr, h_slice, n, &j_f64_for_xi, config,
                );
                #[cfg(target_arch = "aarch64")]
                let result = solver.solve_with_neon_update();
                #[cfg(not(target_arch = "aarch64"))]
                let result = solver.solve();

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

// ── Helper: collect rayon results into numpy arrays ──────────────────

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

// ── sb_microbench: full solver benchmark ────────────────────────────

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (j_flat, h, n, variant, n_iter, dt, n_runs=100, delta=1.0, xi=None, parallel=false))]
fn sb_microbench(
    py: Python<'_>,
    j_flat: PyReadonlyArray1<f64>,
    h: PyReadonlyArray1<f64>,
    n: usize,
    variant: &str,
    n_iter: usize,
    dt: f64,
    n_runs: usize,
    delta: f64,
    xi: Option<f64>,
    parallel: bool,
) -> PyResult<Py<PyDict>> {
    use std::time::Instant;

    let j_slice = j_flat.as_slice()?;
    let h_slice = h.as_slice()?;
    let sb_variant = parse_variant(variant)?;

    let seed = 42u64;
    let config = sb_solver::SBConfig {
        variant: sb_variant, n_iter, dt, delta, xi, seed,
    };

    let samples: Vec<f64> = py.allow_threads(|| {
        run_on_pcore_pool(|| {
            // Warmup
            {
                let mut solver: sb_solver::SBSolver<f32> =
                    sb_solver::SBSolver::new(j_slice, h_slice, n, config);
                if parallel { solver.solve_parallel(); } else { solver.solve(); }
            }

            (0..n_runs).map(|_| {
                let mut solver: sb_solver::SBSolver<f32> =
                    sb_solver::SBSolver::new(j_slice, h_slice, n, config);
                let start = Instant::now();
                if parallel { solver.solve_parallel(); } else { solver.solve(); }
                start.elapsed().as_secs_f64() * 1000.0
            }).collect()
        })
    });

    timing_stats(py, samples, n_iter)
}

// ── sb_microbench_shared: benchmark with shared J ────────────────────

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (j_flat, h, n, variant, n_iter, dt, n_runs=100, delta=1.0, xi=None))]
fn sb_microbench_shared(
    py: Python<'_>,
    j_flat: PyReadonlyArray1<f64>,
    h: PyReadonlyArray1<f64>,
    n: usize,
    variant: &str,
    n_iter: usize,
    dt: f64,
    n_runs: usize,
    delta: f64,
    xi: Option<f64>,
) -> PyResult<Py<PyDict>> {
    use std::time::Instant;

    let j_slice = j_flat.as_slice()?;
    let h_slice = h.as_slice()?;
    let sb_variant = parse_variant(variant)?;

    // Convert once
    let j_f32: Vec<f32> = j_slice.iter().map(|&v| v as f32).collect();

    let seed = 42u64;
    let config = sb_solver::SBConfig {
        variant: sb_variant, n_iter, dt, delta, xi, seed,
    };

    let samples: Vec<f64> = py.allow_threads(|| {
        run_on_pcore_pool(|| {
            // Warmup
            {
                let mut solver = sb_solver::SBSolverRef::new(
                    &j_f32, h_slice, n, j_slice, config,
                );
                #[cfg(target_arch = "aarch64")]
                solver.solve_with_neon_update();
                #[cfg(not(target_arch = "aarch64"))]
                solver.solve();
            }

            (0..n_runs).map(|_| {
                let mut solver = sb_solver::SBSolverRef::new(
                    &j_f32, h_slice, n, j_slice, config,
                );
                let start = Instant::now();
                #[cfg(target_arch = "aarch64")]
                let result = solver.solve_with_neon_update();
                #[cfg(not(target_arch = "aarch64"))]
                let result = solver.solve();
                let _ = result;
                start.elapsed().as_secs_f64() * 1000.0
            }).collect()
        })
    });

    timing_stats(py, samples, n_iter)
}

// ── sb_microbench_sparse: benchmark sparse solver ────────────────────

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (indptr, indices, data, h, n, variant, n_iter, dt, n_runs=100, delta=1.0, xi=None))]
fn sb_microbench_sparse(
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
) -> PyResult<Py<PyDict>> {
    use std::time::Instant;

    let h_slice = h.as_slice()?;
    let sb_variant = parse_variant(variant)?;

    let indptr_slice = indptr.as_slice()?;
    let indices_slice = indices.as_slice()?;
    let data_slice = data.as_slice()?;

    let row_ptr: Vec<u32> = indptr_slice.iter().map(|&v| v as u32).collect();
    let col_idx: Vec<u32> = indices_slice.iter().map(|&v| v as u32).collect();
    let values: Vec<f32> = data_slice.iter().map(|&v| v as f32).collect();
    let csr = sparse::CsrMatrix::from_raw(n, n, row_ptr, col_idx, values);

    // When xi is provided, skip the expensive N×N dense allocation.
    let j_f64_for_xi: Vec<f64> = if xi.is_some() {
        Vec::new()
    } else {
        let mut j_flat = vec![0.0f64; n * n];
        for i in 0..n {
            let start = csr.row_ptr[i] as usize;
            let end = csr.row_ptr[i + 1] as usize;
            for j in start..end {
                let col = csr.col_idx[j] as usize;
                j_flat[i * n + col] = data_slice[j];
            }
        }
        j_flat
    };

    let seed = 42u64;
    let config = sb_solver::SBConfig {
        variant: sb_variant, n_iter, dt, delta, xi, seed,
    };

    let samples: Vec<f64> = py.allow_threads(|| {
        run_on_pcore_pool(|| {
            // Warmup
            {
                let mut solver = sb_solver::SBSolverSparse::new(
                    &csr, h_slice, n, &j_f64_for_xi, config,
                );
                #[cfg(target_arch = "aarch64")]
                solver.solve_with_neon_update();
                #[cfg(not(target_arch = "aarch64"))]
                solver.solve();
            }

            (0..n_runs).map(|_| {
                let mut solver = sb_solver::SBSolverSparse::new(
                    &csr, h_slice, n, &j_f64_for_xi, config,
                );
                let start = Instant::now();
                #[cfg(target_arch = "aarch64")]
                let result = solver.solve_with_neon_update();
                #[cfg(not(target_arch = "aarch64"))]
                let result = solver.solve();
                let _ = result;
                start.elapsed().as_secs_f64() * 1000.0
            }).collect()
        })
    });

    timing_stats(py, samples, n_iter)
}

// ── sb_bench_matvec: isolated dense mat-vec benchmark ────────────────

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (j_flat, h, n, n_runs=1000, kernel="sgemv"))]
fn sb_bench_matvec(
    py: Python<'_>,
    j_flat: PyReadonlyArray1<f64>,
    h: PyReadonlyArray1<f64>,
    n: usize,
    n_runs: usize,
    kernel: &str,
) -> PyResult<Py<PyDict>> {
    let j_slice = j_flat.as_slice()?;
    let _h_slice = h.as_slice()?;

    let matvec_kernel = match kernel {
        "sgemv" => accelerate::MatvecKernel::Sgemv,
        "sgemm" => accelerate::MatvecKernel::Sgemm,
        "simd"  => accelerate::MatvecKernel::Simd,
        other => return Err(pyo3::exceptions::PyValueError::new_err(
            format!("Unknown kernel: {other}. Use 'sgemv', 'sgemm', or 'simd'.")
        )),
    };

    let j_f32: Vec<f32> = j_slice.iter().map(|&v| v as f32).collect();
    let x_f32: Vec<f32> = (0..n).map(|i| {
        let h = ((i as u64).wrapping_mul(1013904223) ^ 0xcafebabe) as f32;
        h / (u32::MAX as f32)
    }).collect();
    let mut y_f32 = vec![0.0f32; n];

    let total_secs: f64 = py.allow_threads(|| {
        run_on_pcore_pool(|| {
            use std::time::Instant;

            for _ in 0..10 {
                accelerate::matvec_f32_dispatch(matvec_kernel, &j_f32, &x_f32, &mut y_f32, n, n);
                std::hint::black_box(&y_f32);
            }

            let start = Instant::now();
            for _ in 0..n_runs {
                accelerate::matvec_f32_dispatch(matvec_kernel, &j_f32, &x_f32, &mut y_f32, n, n);
                std::hint::black_box(&y_f32);
            }
            start.elapsed().as_secs_f64()
        })
    });

    let per_matvec_us = (total_secs / n_runs as f64) * 1e6;
    let flops_per_matvec = 2.0 * (n as f64) * (n as f64);
    let gflops = (flops_per_matvec * n_runs as f64) / total_secs / 1e9;

    let dict = PyDict::new(py);
    dict.set_item("total_secs", total_secs)?;
    dict.set_item("per_matvec_us", per_matvec_us)?;
    dict.set_item("gflops", gflops)?;
    dict.set_item("n", n)?;
    dict.set_item("n_runs", n_runs)?;
    dict.set_item("kernel", kernel)?;

    Ok(dict.into())
}

// ── sb_bench_spmv: isolated sparse mat-vec benchmark ────────────────

#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (indptr, indices, data, n, n_runs=1000, kernel="scalar"))]
fn sb_bench_spmv(
    py: Python<'_>,
    indptr: PyReadonlyArray1<i32>,
    indices: PyReadonlyArray1<i32>,
    data: PyReadonlyArray1<f64>,
    n: usize,
    n_runs: usize,
    kernel: &str,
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
        run_on_pcore_pool(|| {
            use std::time::Instant;

            // Warmup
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

// ── Module registration ─────────────────────────────────────────────

#[cfg(feature = "python")]
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sb_solve, m)?)?;
    m.add_function(wrap_pyfunction!(sb_solve_shared, m)?)?;
    m.add_function(wrap_pyfunction!(sb_solve_sparse, m)?)?;
    m.add_function(wrap_pyfunction!(sb_microbench, m)?)?;
    m.add_function(wrap_pyfunction!(sb_microbench_shared, m)?)?;
    m.add_function(wrap_pyfunction!(sb_microbench_sparse, m)?)?;
    m.add_function(wrap_pyfunction!(sb_bench_matvec, m)?)?;
    m.add_function(wrap_pyfunction!(sb_bench_spmv, m)?)?;
    Ok(())
}
