pub mod simd_ops;
pub mod bench;
pub mod portfolio;
pub mod sb_solver;
mod benchmarks;

#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use numpy::PyReadonlyArray1;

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

#[cfg(feature = "python")]
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(array_sum, m)?)?;
    m.add_function(wrap_pyfunction!(run_microbench, m)?)?;
    Ok(())
}
