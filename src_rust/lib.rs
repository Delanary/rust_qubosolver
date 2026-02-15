pub mod simd_ops;
pub mod bench;
pub mod portfolio;
pub mod sb_solver;
mod benchmarks;

#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use numpy::{PyReadonlyArray1, PyArray2};
#[cfg(feature = "python")]
use rayon::prelude::*;

#[cfg(feature = "python")]
#[pyfunction]
fn array_sum(a: PyReadonlyArray1<f64>) -> PyResult<f64> {
    Ok(simd_ops::simd_sum(&a.as_array()))
}

#[cfg(feature = "python")]
#[pyfunction]
fn run_microbench() {
    benchmarks::run();
}

/// Solve an Ising problem with Simulated Bifurcation across multiple seeds in parallel.
///
/// Args:
///     j_flat: Coupling matrix, shape (N*N,), flat row-major, zero diagonal.
///     h: Bias vector, shape (N,).
///     n: Problem size N.
///     variant: "BSB" or "DSB".
///     n_iter: Number of solver iterations.
///     dt: Time step.
///     seeds: Array of RNG seeds, shape (n_seeds,).
///     delta: Bifurcation parameter (default 1.0).
///     xi: Coupling scale. None = auto-compute from J.
///
/// Returns:
///     (spins, x_final): Two f32 arrays of shape (n_seeds, N).
///     spins[i] contains the final spin signs for seed i.
///     x_final[i] contains the continuous x values for seed i.
#[cfg(feature = "python")]
#[pyfunction]
#[pyo3(signature = (j_flat, h, n, variant, n_iter, dt, seeds, delta=1.0, xi=None))]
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
) -> PyResult<(Py<PyArray2<f32>>, Py<PyArray2<f32>>)> {
    let j_slice = j_flat.as_slice()?;
    let h_slice = h.as_slice()?;
    let seeds_slice = seeds.as_slice()?;

    let sb_variant = match variant {
        "BSB" | "bsb" => sb_solver::SBVariant::BSB,
        "DSB" | "dsb" => sb_solver::SBVariant::DSB,
        other => return Err(pyo3::exceptions::PyValueError::new_err(
            format!("Unknown variant: {other}. Use 'BSB' or 'DSB'.")
        )),
    };

    // Run all seeds in parallel, releasing the GIL
    let results: Vec<(Vec<f32>, Vec<f32>)> = py.allow_threads(|| {
        seeds_slice.par_iter().map(|&seed| {
            let config = sb_solver::SBConfig {
                variant: sb_variant,
                n_iter,
                dt,
                delta,
                xi,
                seed,
            };
            let mut solver: sb_solver::SBSolver<f32> =
                sb_solver::SBSolver::new(j_slice, h_slice, n, config);
            let result = solver.solve();
            (result.spins, result.x_final)
        }).collect()
    });

    // Unzip into Vec<Vec<f32>> for each output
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
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(array_sum, m)?)?;
    m.add_function(wrap_pyfunction!(run_microbench, m)?)?;
    m.add_function(wrap_pyfunction!(sb_solve, m)?)?;
    Ok(())
}
