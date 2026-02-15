/// CSR sparse matrix and SpMV kernels for comparison benchmarking.
///
/// Kernel variants:
///   - `spmv_scalar`: Baseline scalar CSR loop
///   - `spmv_neon`:   NEON 4-wide FMA with scalar gather from x[col_idx]
///
/// At N=800 with 6% density (Gset G1):
///   - CSR footprint: ~300 KB (values + col_idx + row_ptr) → fits in L2
///   - x vector: 3.2 KB → fits in L1d
///   - Expected speedup over dense: 3-5x (eliminates 94% of zero FLOPs)

use crate::sb_solver::Float;

// ── CSR matrix ────────────────────────────────────────────────────────

pub struct CsrMatrix<T: Float> {
    pub n_rows: usize,
    pub n_cols: usize,
    pub row_ptr: Vec<u32>,   // len = n_rows + 1
    pub col_idx: Vec<u32>,   // len = nnz
    pub values: Vec<T>,      // len = nnz
}

impl<T: Float> CsrMatrix<T> {
    /// Build from raw CSR arrays (typically from scipy.sparse.csr_matrix).
    pub fn from_raw(
        n_rows: usize,
        n_cols: usize,
        row_ptr: Vec<u32>,
        col_idx: Vec<u32>,
        values: Vec<T>,
    ) -> Self {
        assert_eq!(row_ptr.len(), n_rows + 1);
        assert_eq!(col_idx.len(), values.len());
        CsrMatrix { n_rows, n_cols, row_ptr, col_idx, values }
    }

    /// Build from dense f64 row-major matrix (for testing).
    pub fn from_dense_f64(data: &[f64], n_rows: usize, n_cols: usize) -> Self {
        assert_eq!(data.len(), n_rows * n_cols);
        let mut row_ptr = Vec::with_capacity(n_rows + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();

        row_ptr.push(0u32);
        for i in 0..n_rows {
            for j in 0..n_cols {
                let v = data[i * n_cols + j];
                if v != 0.0 {
                    col_idx.push(j as u32);
                    values.push(T::from_f64(v));
                }
            }
            row_ptr.push(col_idx.len() as u32);
        }

        CsrMatrix { n_rows, n_cols, row_ptr, col_idx, values }
    }

    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    pub fn density(&self) -> f64 {
        self.nnz() as f64 / (self.n_rows as f64 * self.n_cols as f64)
    }

    /// Dispatch to the best available SpMV kernel.
    pub fn spmv(&self, x: &[T], y: &mut [T]) {
        spmv_scalar(self, x, y);
    }
}

// ── Scalar SpMV (baseline) ───────────────────────────────────────────

/// Baseline CSR sparse mat-vec: y = A * x.
/// Simple scalar loop, no SIMD.
#[inline(never)]
pub fn spmv_scalar<T: Float>(csr: &CsrMatrix<T>, x: &[T], y: &mut [T]) {
    debug_assert_eq!(x.len(), csr.n_cols);
    debug_assert_eq!(y.len(), csr.n_rows);

    for i in 0..csr.n_rows {
        let start = csr.row_ptr[i] as usize;
        let end = csr.row_ptr[i + 1] as usize;
        let mut acc = T::ZERO;

        for j in start..end {
            let col = csr.col_idx[j] as usize;
            acc = acc + csr.values[j] * x[col];
        }

        y[i] = acc;
    }
}

// ── NEON SpMV (f32, aarch64) ─────────────────────────────────────────

/// NEON-optimized CSR SpMV for f32.
/// Uses 4-wide accumulator with scalar gather from x[col_idx].
/// Each row accumulates using FMA. The x vector (3.2 KB at N=800) fits in L1d,
/// so the gathers are effectively free even with random access patterns.
#[cfg(target_arch = "aarch64")]
#[no_mangle]
#[inline(never)]
pub fn spmv_neon_f32(csr: &CsrMatrix<f32>, x: &[f32], y: &mut [f32]) {
    use std::arch::aarch64::*;

    debug_assert_eq!(x.len(), csr.n_cols);
    debug_assert_eq!(y.len(), csr.n_rows);

    let vals = &csr.values;
    let cols = &csr.col_idx;

    for i in 0..csr.n_rows {
        let start = csr.row_ptr[i] as usize;
        let end = csr.row_ptr[i + 1] as usize;
        let row_nnz = end - start;

        if row_nnz == 0 {
            y[i] = 0.0;
            continue;
        }

        let chunks = row_nnz / 4;
        let mut acc: f32;

        unsafe {
            let mut vacc = vdupq_n_f32(0.0);
            let pv = vals.as_ptr();
            let pc = cols.as_ptr();

            for c in 0..chunks {
                let base = start + c * 4;

                // Load 4 values contiguously
                let vv = vld1q_f32(pv.add(base));

                // Gather 4 x entries by column index (scalar gather — no hardware gather on NEON)
                let c0 = *pc.add(base) as usize;
                let c1 = *pc.add(base + 1) as usize;
                let c2 = *pc.add(base + 2) as usize;
                let c3 = *pc.add(base + 3) as usize;

                let vx = vld1q_f32(
                    [x[c0], x[c1], x[c2], x[c3]].as_ptr()
                );

                vacc = vfmaq_f32(vacc, vv, vx);
            }

            // Horizontal sum of 4-wide accumulator
            acc = vgetq_lane_f32(vacc, 0) + vgetq_lane_f32(vacc, 1)
                + vgetq_lane_f32(vacc, 2) + vgetq_lane_f32(vacc, 3);
        }

        // Scalar tail
        for j in (start + chunks * 4)..end {
            let col = cols[j] as usize;
            acc += vals[j] * x[col];
        }

        y[i] = acc;
    }
}

// ── Dispatch wrapper ─────────────────────────────────────────────────

/// SpMV dispatch: uses NEON on aarch64 for f32, scalar fallback otherwise.
impl CsrMatrix<f32> {
    #[inline]
    pub fn spmv_best(&self, x: &[f32], y: &mut [f32]) {
        #[cfg(target_arch = "aarch64")]
        {
            spmv_neon_f32(self, x, y);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            spmv_scalar(self, x, y);
        }
    }
}
