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
                let vv = vld1q_f32(pv.add(base));
                let c0 = *pc.add(base) as usize;
                let c1 = *pc.add(base + 1) as usize;
                let c2 = *pc.add(base + 2) as usize;
                let c3 = *pc.add(base + 3) as usize;
                let vx = vld1q_f32([x[c0], x[c1], x[c2], x[c3]].as_ptr());
                vacc = vfmaq_f32(vacc, vv, vx);
            }

            acc = vgetq_lane_f32(vacc, 0) + vgetq_lane_f32(vacc, 1)
                + vgetq_lane_f32(vacc, 2) + vgetq_lane_f32(vacc, 3);
        }

        for j in (start + chunks * 4)..end {
            let col = cols[j] as usize;
            acc += vals[j] * x[col];
        }

        y[i] = acc;
    }
}


/// NEON-optimized CSR SpMV with fused sign: y = A * sign(x).
/// Eliminates the separate compute_sign_x pass and sign_x buffer.
/// sign(v) = 1.0 if v >= 0, -1.0 otherwise (branchless via NEON compare+bsl).
#[cfg(target_arch = "aarch64")]
#[no_mangle]
#[inline(never)]
pub fn spmv_sign_neon_f32(csr: &CsrMatrix<f32>, x: &[f32], y: &mut [f32]) {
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
            let v_one = vdupq_n_f32(1.0);
            let v_neg_one = vdupq_n_f32(-1.0);
            let v_zero = vdupq_n_f32(0.0);
            let pv = vals.as_ptr();
            let pc = cols.as_ptr();

            for c in 0..chunks {
                let base = start + c * 4;
                let vv = vld1q_f32(pv.add(base));
                let c0 = *pc.add(base) as usize;
                let c1 = *pc.add(base + 1) as usize;
                let c2 = *pc.add(base + 2) as usize;
                let c3 = *pc.add(base + 3) as usize;
                let vx_raw = vld1q_f32([x[c0], x[c1], x[c2], x[c3]].as_ptr());
                let ge_zero = vcgeq_f32(vx_raw, v_zero);
                let vx_sign = vbslq_f32(ge_zero, v_one, v_neg_one);
                vacc = vfmaq_f32(vacc, vv, vx_sign);
            }

            acc = vgetq_lane_f32(vacc, 0) + vgetq_lane_f32(vacc, 1)
                + vgetq_lane_f32(vacc, 2) + vgetq_lane_f32(vacc, 3);
        }

        for j in (start + chunks * 4)..end {
            let col = cols[j] as usize;
            let s = if x[col] >= 0.0 { 1.0f32 } else { -1.0f32 };
            acc += vals[j] * s;
        }

        y[i] = acc;
    }
}

/// Scalar fallback: y = A * sign(x).
#[inline(never)]
pub fn spmv_sign_scalar<T: Float>(csr: &CsrMatrix<T>, x: &[T], y: &mut [T]) {
    debug_assert_eq!(x.len(), csr.n_cols);
    debug_assert_eq!(y.len(), csr.n_rows);

    for i in 0..csr.n_rows {
        let start = csr.row_ptr[i] as usize;
        let end = csr.row_ptr[i + 1] as usize;
        let mut acc = T::ZERO;

        for j in start..end {
            let col = csr.col_idx[j] as usize;
            let s = if x[col] >= T::ZERO { T::ONE } else { T::NEG_ONE };
            acc = acc + csr.values[j] * s;
        }

        y[i] = acc;
    }
}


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

    /// Fused sign(x) + SpMV: y = A * sign(x). For DSB variant.
    #[inline]
    pub fn spmv_sign_best(&self, x: &[f32], y: &mut [f32]) {
        #[cfg(target_arch = "aarch64")]
        {
            spmv_sign_neon_f32(self, x, y);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            spmv_sign_scalar(self, x, y);
        }
    }

    /// Bitmask-based sign SpMV: y = A * sign_from_bitmask.
    /// The bitmask has bit j set if x[j] >= 0 (sign = +1), clear if x[j] < 0 (sign = -1).
    /// Bitmask is N/8 bytes — always fits in L1, eliminates float gathers for sign.
    #[inline]
    pub fn spmv_signbits_best(&self, sign_bits: &[u8], y: &mut [f32]) {
        #[cfg(target_arch = "aarch64")]
        {
            spmv_signbits_neon_f32(self, sign_bits, y);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            spmv_signbits_scalar(self, sign_bits, y);
        }
    }
}


/// Build sign bitmask from x[]: bit j = (x[j] >= 0).
/// Bitmask length = ceil(n / 8).
#[inline]
pub fn build_sign_bitmask(x: &[f32], mask: &mut [u8]) {
    let n = x.len();
    let chunks = n / 8;
    for c in 0..chunks {
        let base = c * 8;
        let mut byte = 0u8;
        for b in 0..8 {
            if x[base + b] >= 0.0 {
                byte |= 1 << b;
            }
        }
        mask[c] = byte;
    }
    let rem = n % 8;
    if rem > 0 {
        let base = chunks * 8;
        let mut byte = 0u8;
        for b in 0..rem {
            if x[base + b] >= 0.0 {
                byte |= 1 << b;
            }
        }
        mask[chunks] = byte;
    }
}

/// Sign from bitmask: +1.0 if bit set, -1.0 if clear.
#[inline(always)]
fn sign_from_bit(mask: &[u8], idx: usize) -> f32 {
    let byte = unsafe { *mask.get_unchecked(idx >> 3) };
    if (byte >> (idx & 7)) & 1 != 0 { 1.0 } else { -1.0 }
}

/// NEON SpMV using sign bitmask: y = A * sign_bits.
#[cfg(target_arch = "aarch64")]
#[no_mangle]
#[inline(never)]
pub fn spmv_signbits_neon_f32(csr: &CsrMatrix<f32>, sign_bits: &[u8], y: &mut [f32]) {
    use std::arch::aarch64::*;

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
                let vv = vld1q_f32(pv.add(base));

                // Gather signs from bitmask — byte loads, much cheaper than float gathers
                let c0 = *pc.add(base) as usize;
                let c1 = *pc.add(base + 1) as usize;
                let c2 = *pc.add(base + 2) as usize;
                let c3 = *pc.add(base + 3) as usize;

                let vs = vld1q_f32([
                    sign_from_bit(sign_bits, c0),
                    sign_from_bit(sign_bits, c1),
                    sign_from_bit(sign_bits, c2),
                    sign_from_bit(sign_bits, c3),
                ].as_ptr());

                vacc = vfmaq_f32(vacc, vv, vs);
            }

            acc = vgetq_lane_f32(vacc, 0) + vgetq_lane_f32(vacc, 1)
                + vgetq_lane_f32(vacc, 2) + vgetq_lane_f32(vacc, 3);
        }

        for j in (start + chunks * 4)..end {
            let col = cols[j] as usize;
            acc += vals[j] * sign_from_bit(sign_bits, col);
        }

        y[i] = acc;
    }
}

/// Scalar fallback for bitmask SpMV.
#[inline(never)]
pub fn spmv_signbits_scalar(csr: &CsrMatrix<f32>, sign_bits: &[u8], y: &mut [f32]) {
    for i in 0..csr.n_rows {
        let start = csr.row_ptr[i] as usize;
        let end = csr.row_ptr[i + 1] as usize;
        let mut acc = 0.0f32;
        for j in start..end {
            let col = csr.col_idx[j] as usize;
            acc += csr.values[j] * sign_from_bit(sign_bits, col);
        }
        y[i] = acc;
    }
}


const SELL_C: usize = 4;

pub struct SellCMatrix {
    pub n_rows: usize,
    pub n_cols: usize,
    /// Number of slices = ceil(n_rows / C)
    pub n_slices: usize,
    /// Offset into values/col_idx for each slice. len = n_slices + 1
    pub slice_ptr: Vec<u32>,
    /// Width (max nnz) of each slice. len = n_slices
    pub slice_width: Vec<u16>,
    /// Column indices, column-major within each C-row slice. len = total padded nnz
    pub col_idx: Vec<u32>,
    /// Values, column-major within each C-row slice. len = total padded nnz
    pub values: Vec<f32>,
    /// Permutation: sell_row -> original_row. len = n_rows (padded to multiple of C)
    pub perm: Vec<u32>,
    /// Inverse permutation: original_row -> sell_row. len = n_rows
    pub inv_perm: Vec<u32>,
}

impl SellCMatrix {
    /// Build SELL-C-σ from a CSR matrix. σ = full sort (all rows sorted by nnz).
    pub fn from_csr(csr: &CsrMatrix<f32>) -> Self {
        let n = csr.n_rows;
        let n_padded = (n + SELL_C - 1) / SELL_C * SELL_C;
        let n_slices = n_padded / SELL_C;

        let mut row_nnz: Vec<(u32, u32)> = (0..n)
            .map(|i| {
                let nnz = csr.row_ptr[i + 1] - csr.row_ptr[i];
                (nnz, i as u32)
            })
            .collect();
        row_nnz.sort_unstable_by(|a, b| b.0.cmp(&a.0));

        while row_nnz.len() < n_padded {
            row_nnz.push((0, 0));
        }

        let perm: Vec<u32> = row_nnz.iter().map(|&(_, orig)| orig).collect();
        let mut inv_perm = vec![0u32; n];
        for (sell_row, &(_, orig)) in row_nnz.iter().enumerate().take(n) {
            inv_perm[orig as usize] = sell_row as u32;
        }

        let mut slice_ptr = Vec::with_capacity(n_slices + 1);
        let mut slice_width_vec = Vec::with_capacity(n_slices);
        let mut col_idx_out = Vec::new();
        let mut values_out = Vec::new();

        slice_ptr.push(0u32);

        for s in 0..n_slices {
            let base = s * SELL_C;
            let w = row_nnz[base].0 as usize;
            slice_width_vec.push(w as u16);

            for j in 0..w {
                for r in 0..SELL_C {
                    let sell_row = base + r;
                    let orig = row_nnz[sell_row].1 as usize;
                    let row_start = csr.row_ptr[orig] as usize;
                    let row_end = csr.row_ptr[orig + 1] as usize;
                    let row_len = row_end - row_start;

                    if j < row_len {
                        col_idx_out.push(csr.col_idx[row_start + j]);
                        values_out.push(csr.values[row_start + j]);
                    } else {
                        col_idx_out.push(0);
                        values_out.push(0.0);
                    }
                }
            }

            slice_ptr.push(col_idx_out.len() as u32);
        }

        SellCMatrix {
            n_rows: n,
            n_cols: csr.n_cols,
            n_slices,
            slice_ptr,
            slice_width: slice_width_vec,
            col_idx: col_idx_out,
            values: values_out,
            perm,
            inv_perm,
        }
    }

    pub fn nnz_padded(&self) -> usize {
        self.values.len()
    }

    /// Dispatch to best SpMV kernel: y = A * x.
    /// NOTE: y is written in SELL-C row order (permuted). Use unpermute_into() after.
    #[inline]
    pub fn spmv_best(&self, x: &[f32], y: &mut [f32]) {
        #[cfg(target_arch = "aarch64")]
        {
            spmv_sellc_neon_f32(self, x, y);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            spmv_sellc_scalar(self, x, y);
        }
    }

    /// Dispatch to best fused sign SpMV: y = A * sign(x).
    /// y is in SELL-C row order (permuted).
    #[inline]
    pub fn spmv_sign_best(&self, x: &[f32], y: &mut [f32]) {
        #[cfg(target_arch = "aarch64")]
        {
            spmv_sign_sellc_neon_f32(self, x, y);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            spmv_sign_sellc_scalar(self, x, y);
        }
    }

    /// Unpermute y from SELL-C order to original row order.
    #[inline]
    pub fn unpermute_into(&self, y_sell: &[f32], y_orig: &mut [f32]) {
        for sell_row in 0..self.n_rows {
            let orig_row = self.perm[sell_row] as usize;
            y_orig[orig_row] = y_sell[sell_row];
        }
    }

    /// Permute x from original order to SELL-C row order.
    #[inline]
    pub fn permute_into(&self, x_orig: &[f32], x_sell: &mut [f32]) {
        for orig_row in 0..self.n_rows {
            let sell_row = self.inv_perm[orig_row] as usize;
            x_sell[sell_row] = x_orig[orig_row];
        }
    }
}


/// Scalar SELL-C SpMV: y = A * x. y is in SELL-C row order.
/// x is in ORIGINAL column order (column indices are original).
#[inline(never)]
pub fn spmv_sellc_scalar(sell: &SellCMatrix, x: &[f32], y: &mut [f32]) {
    let n_padded = sell.n_slices * SELL_C;
    debug_assert!(y.len() >= n_padded);

    for s in 0..sell.n_slices {
        let base_row = s * SELL_C;
        let start = sell.slice_ptr[s] as usize;
        let w = sell.slice_width[s] as usize;

        let mut acc = [0.0f32; SELL_C];

        for j in 0..w {
            let off = start + j * SELL_C;
            for r in 0..SELL_C {
                let col = sell.col_idx[off + r] as usize;
                acc[r] += sell.values[off + r] * x[col];
            }
        }

        for r in 0..SELL_C {
            y[base_row + r] = acc[r];
        }
    }
}

/// Scalar SELL-C fused sign SpMV: y = A * sign(x). y in SELL-C order.
#[inline(never)]
pub fn spmv_sign_sellc_scalar(sell: &SellCMatrix, x: &[f32], y: &mut [f32]) {
    let n_padded = sell.n_slices * SELL_C;
    debug_assert!(y.len() >= n_padded);

    for s in 0..sell.n_slices {
        let base_row = s * SELL_C;
        let start = sell.slice_ptr[s] as usize;
        let w = sell.slice_width[s] as usize;

        let mut acc = [0.0f32; SELL_C];

        for j in 0..w {
            let off = start + j * SELL_C;
            for r in 0..SELL_C {
                let col = sell.col_idx[off + r] as usize;
                let sign = if x[col] >= 0.0 { 1.0f32 } else { -1.0f32 };
                acc[r] += sell.values[off + r] * sign;
            }
        }

        for r in 0..SELL_C {
            y[base_row + r] = acc[r];
        }
    }
}


/// NEON SELL-C SpMV: y = A * x.
/// Each iteration processes 4 rows simultaneously via contiguous NEON loads.
/// The gather from x[col] is still scalar (4 lane insertions), but the
/// values load is a single contiguous vld1q_f32 — no gather needed.
#[cfg(target_arch = "aarch64")]
#[no_mangle]
#[inline(never)]
pub fn spmv_sellc_neon_f32(sell: &SellCMatrix, x: &[f32], y: &mut [f32]) {
    use std::arch::aarch64::*;

    let pv = sell.values.as_ptr();
    let pc = sell.col_idx.as_ptr();

    for s in 0..sell.n_slices {
        let base_row = s * SELL_C;
        let start = sell.slice_ptr[s] as usize;
        let w = sell.slice_width[s] as usize;

        unsafe {
            let mut vacc = vdupq_n_f32(0.0);

            for j in 0..w {
                let off = start + j * SELL_C;
                // Contiguous load of 4 values (one per row in slice)
                let vv = vld1q_f32(pv.add(off));
                // Gather x[col] for each of the 4 rows
                let c0 = *pc.add(off) as usize;
                let c1 = *pc.add(off + 1) as usize;
                let c2 = *pc.add(off + 2) as usize;
                let c3 = *pc.add(off + 3) as usize;
                let vx = vld1q_f32([x[c0], x[c1], x[c2], x[c3]].as_ptr());
                vacc = vfmaq_f32(vacc, vv, vx);
            }

            vst1q_f32(y.as_mut_ptr().add(base_row), vacc);
        }
    }
}

/// NEON SELL-C fused sign SpMV: y = A * sign(x).
#[cfg(target_arch = "aarch64")]
#[no_mangle]
#[inline(never)]
pub fn spmv_sign_sellc_neon_f32(sell: &SellCMatrix, x: &[f32], y: &mut [f32]) {
    use std::arch::aarch64::*;

    let pv = sell.values.as_ptr();
    let pc = sell.col_idx.as_ptr();

    for s in 0..sell.n_slices {
        let base_row = s * SELL_C;
        let start = sell.slice_ptr[s] as usize;
        let w = sell.slice_width[s] as usize;

        unsafe {
            let mut vacc = vdupq_n_f32(0.0);
            let v_one = vdupq_n_f32(1.0);
            let v_neg_one = vdupq_n_f32(-1.0);
            let v_zero = vdupq_n_f32(0.0);

            for j in 0..w {
                let off = start + j * SELL_C;
                let vv = vld1q_f32(pv.add(off));
                let c0 = *pc.add(off) as usize;
                let c1 = *pc.add(off + 1) as usize;
                let c2 = *pc.add(off + 2) as usize;
                let c3 = *pc.add(off + 3) as usize;
                let vx_raw = vld1q_f32([x[c0], x[c1], x[c2], x[c3]].as_ptr());
                let ge_zero = vcgeq_f32(vx_raw, v_zero);
                let vx_sign = vbslq_f32(ge_zero, v_one, v_neg_one);
                vacc = vfmaq_f32(vacc, vv, vx_sign);
            }

            vst1q_f32(y.as_mut_ptr().add(base_row), vacc);
        }
    }
}
