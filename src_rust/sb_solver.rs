use crate::simd_ops;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::ops::{Add, Mul, Neg, Sub};


pub trait Float:
    Copy + Default + Send + Sync + 'static
    + Add<Output = Self> + Sub<Output = Self>
    + Mul<Output = Self> + Neg<Output = Self>
    + PartialOrd
{
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
    fn dot(a: &[Self], b: &[Self]) -> Self;

    /// Dense matrix-vector: y = A * x, A is m-by-n row-major.
    /// Default: row-by-row dot products. Overridden for f32 on macOS (Accelerate).
    fn matvec(a: &[Self], x: &[Self], y: &mut [Self], m: usize, n: usize) {
        for i in 0..m {
            let row = &a[i * n..(i + 1) * n];
            y[i] = Self::dot(row, x);
        }
    }

    const ZERO: Self;
    const ONE: Self;
    const NEG_ONE: Self;
}

impl Float for f64 {
    #[inline(always)] fn from_f64(v: f64) -> Self { v }
    #[inline(always)] fn to_f64(self) -> f64 { self }
    #[inline(always)] fn abs(self) -> Self { f64::abs(self) }
    #[inline(always)] fn sqrt(self) -> Self { f64::sqrt(self) }
    #[inline(always)] fn dot(a: &[Self], b: &[Self]) -> Self {
        simd_ops::simd_dot_f64(a, b)
    }
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const NEG_ONE: Self = -1.0;
}

impl Float for f32 {
    #[inline(always)] fn from_f64(v: f64) -> Self { v as f32 }
    #[inline(always)] fn to_f64(self) -> f64 { self as f64 }
    #[inline(always)] fn abs(self) -> Self { f32::abs(self) }
    #[inline(always)] fn sqrt(self) -> Self { f32::sqrt(self) }
    #[inline(always)] fn dot(a: &[Self], b: &[Self]) -> Self {
        simd_ops::simd_dot_f32(a, b)
    }
    #[inline(always)] fn matvec(a: &[Self], x: &[Self], y: &mut [Self], m: usize, n: usize) {
        crate::accelerate::matvec_f32(a, x, y, m, n);
    }
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const NEG_ONE: Self = -1.0;
}

#[inline(always)]
fn signum<T: Float>(x: T) -> T {
    if x > T::ZERO { T::ONE } else if x < T::ZERO { T::NEG_ONE } else { T::ZERO }
}


#[derive(Clone, Copy, Debug)]
pub enum SBVariant {
    BSB,
    DSB,
}

#[derive(Clone, Copy)]
pub struct SBConfig {
    pub variant: SBVariant,
    pub n_iter: usize,
    pub dt: f64,
    pub delta: f64,
    pub xi: f64,
    pub seed: u64,
}

impl Default for SBConfig {
    fn default() -> Self {
        SBConfig {
            variant: SBVariant::BSB,
            n_iter: 5000,
            dt: 0.05,
            delta: 1.0,
            xi: 1.0,
            seed: 42,
        }
    }
}

pub struct SBResult<T> {
    pub spins: Vec<T>,
    pub x_final: Vec<T>,
}


pub struct SBState<T: Float> {
    pub n: usize,
    pub h: Vec<T>,
    pub x: Vec<T>,
    pub y: Vec<T>,
    pub jx: Vec<T>,
    pub sign_x: Vec<T>,
    pub dt_xi: T,
    pub dt_delta: T,
    pub dt: T,
    pub delta: T,
    pub n_iter: usize,
    pub variant: SBVariant,
}

impl<T: Float> SBState<T> {
    /// Create state from Ising parameters (f64) and config.
    /// `config.xi` must be precomputed by the caller.
    pub fn new(h_f64: &[f64], n: usize, config: SBConfig) -> Self {
        assert_eq!(h_f64.len(), n);

        let h: Vec<T> = h_f64.iter().map(|&v| T::from_f64(v)).collect();
        let xi_f64 = config.xi;

        let dt = T::from_f64(config.dt);
        let delta = T::from_f64(config.delta);
        let dt_xi = T::from_f64(config.dt * xi_f64);
        let dt_delta = T::from_f64(config.dt * config.delta);

        let mut rng = SmallRng::seed_from_u64(config.seed);
        let x: Vec<T> = (0..n).map(|_| T::from_f64(0.02 * (rng.random::<f64>() - 0.5))).collect();
        let y: Vec<T> = (0..n).map(|_| T::from_f64(0.02 * (rng.random::<f64>() - 0.5))).collect();
        let jx = vec![T::ZERO; n];
        let sign_x = vec![T::ZERO; n];

        SBState {
            n, h, x, y, jx, sign_x,
            dt, delta, dt_xi, dt_delta,
            n_iter: config.n_iter,
            variant: config.variant,
        }
    }

    fn extract_result(&self) -> SBResult<T> {
        let spins: Vec<T> = self.x.iter().map(|&v| signum(v)).collect();
        let x_final = self.x.clone();
        SBResult { spins, x_final }
    }
}


/// Scalar BSB update (original). Branchy saturation.
#[inline(never)]
pub fn update_bsb_scalar<T: Float>(s: &mut SBState<T>, p_t: T) {
    let n = s.n;
    let dt_xi = s.dt_xi;
    let dt_delta = s.dt_delta;
    let pump_coeff = s.dt * (s.delta - p_t);

    for i in 0..n {
        s.y[i] = s.y[i] + dt_xi * (s.jx[i] - s.h[i]) - pump_coeff * s.x[i];
        s.x[i] = s.x[i] + dt_delta * s.y[i];

        if s.x[i] > T::ONE {
            s.x[i] = T::ONE;
            s.y[i] = T::ZERO;
        } else if s.x[i] < T::NEG_ONE {
            s.x[i] = T::NEG_ONE;
            s.y[i] = T::ZERO;
        }
    }
}

/// Scalar DSB update: computes sign(x) first, then same element-wise update as BSB.
/// The sign(x) is written into s.sign_x for the caller to use in the mat-vec.
#[inline(never)]
pub fn update_dsb_scalar<T: Float>(s: &mut SBState<T>, p_t: T) {
    // Pass 2 is identical to BSB
    update_bsb_scalar(s, p_t);
}

/// Compute sign(x) into sign_x buffer (used before DSB mat-vec).
#[inline]
pub fn compute_sign_x<T: Float>(s: &mut SBState<T>) {
    for i in 0..s.n {
        s.sign_x[i] = signum(s.x[i]);
    }
}

/// NEON-vectorized BSB/DSB update for f32.
/// Uses vfmaq_f32 for y/x updates, branchless saturation via vmin/vmax/vbsl.
/// All vectors (x, y, jx, h) at N=800 = 16 KB total → fits in L1d.
#[cfg(target_arch = "aarch64")]
#[no_mangle]
#[inline(never)]
pub fn update_bsb_neon_f32(
    x: &mut [f32], y: &mut [f32], jx: &[f32], h: &[f32],
    dt_xi: f32, pump_coeff: f32, dt_delta: f32, n: usize,
) {
    use std::arch::aarch64::*;
    let chunks = n / 4;

    unsafe {
        let v_dt_xi = vdupq_n_f32(dt_xi);
        let v_pump = vdupq_n_f32(pump_coeff);
        let v_dt_delta = vdupq_n_f32(dt_delta);
        let v_one = vdupq_n_f32(1.0);
        let v_neg_one = vdupq_n_f32(-1.0);
        let v_zero = vdupq_n_f32(0.0);

        let px = x.as_mut_ptr();
        let py = y.as_mut_ptr();
        let pjx = jx.as_ptr();
        let ph = h.as_ptr();

        for i in 0..chunks {
            let base = i * 4;

            let vx = vld1q_f32(px.add(base));
            let vy = vld1q_f32(py.add(base));
            let vjx = vld1q_f32(pjx.add(base));
            let vh = vld1q_f32(ph.add(base));

            // y += dt_xi * (jx - h) - pump * x
            let diff = vsubq_f32(vjx, vh);
            let mut new_y = vfmaq_f32(vy, v_dt_xi, diff);          // vy + dt_xi * diff
            new_y = vfmsq_f32(new_y, v_pump, vx);                   // new_y - pump * x

            // x += dt_delta * new_y
            let mut new_x = vfmaq_f32(vx, v_dt_delta, new_y);       // vx + dt_delta * new_y

            // Branchless saturation: clamp x to [-1, 1], zero y where clamped
            let over = vcgtq_f32(new_x, v_one);
            let under = vcltq_f32(new_x, v_neg_one);
            let clamped = vorrq_u32(over, under);

            new_x = vminq_f32(new_x, v_one);
            new_x = vmaxq_f32(new_x, v_neg_one);
            new_y = vbslq_f32(clamped, v_zero, new_y);

            vst1q_f32(px.add(base), new_x);
            vst1q_f32(py.add(base), new_y);
        }
    }

    // Scalar tail
    for i in (chunks * 4)..n {
        y[i] = y[i] + dt_xi * (jx[i] - h[i]) - pump_coeff * x[i];
        x[i] = x[i] + dt_delta * y[i];

        if x[i] > 1.0 {
            x[i] = 1.0;
            y[i] = 0.0;
        } else if x[i] < -1.0 {
            x[i] = -1.0;
            y[i] = 0.0;
        }
    }
}

/// Wrapper: NEON update dispatched from SBState for f32.
#[cfg(target_arch = "aarch64")]
fn update_bsb_neon_dispatch(s: &mut SBState<f32>, p_t: f32) {
    let pump_coeff = s.dt * (s.delta - p_t);
    update_bsb_neon_f32(
        &mut s.x, &mut s.y, &s.jx, &s.h,
        s.dt_xi, pump_coeff, s.dt_delta, s.n,
    );
}


/// Compute xi from dense J (f64, row-major, n×n).
pub fn compute_xi_dense(j_f64: &[f64], n: usize) -> f64 {
    let j2_sum: f64 = j_f64.iter().map(|v| v * v).sum();
    if j2_sum > 0.0 {
        0.5 * ((n as f64 - 1.0).sqrt()) / j2_sum.sqrt()
    } else {
        1.0
    }
}

/// Compute xi from sparse data values (avoids N×N dense allocation).
pub fn compute_xi_sparse(data: &[f64], n: usize) -> f64 {
    let j2_sum: f64 = data.iter().map(|v| v * v).sum();
    if j2_sum > 0.0 {
        0.5 * ((n as f64 - 1.0).sqrt()) / j2_sum.sqrt()
    } else {
        1.0
    }
}


/// Trait for computing jx each iteration. Implementors choose the kernel.
pub trait MatVecProvider {
    fn compute_jx_bsb(&mut self, state: &mut SBState<f32>);
    fn compute_jx_dsb(&mut self, state: &mut SBState<f32>);
}

/// Single solve loop shared by all solver variants.
pub fn solve_loop(
    provider: &mut impl MatVecProvider,
    state: &mut SBState<f32>,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> SBResult<f32> {
    let n_iter = state.n_iter;
    let denom = if n_iter > 1 { (n_iter - 1) as f64 } else { 1.0 };

    match state.variant {
        SBVariant::BSB => {
            for t in 0..n_iter {
                if t & 127 == 0 {
                    if let Some(c) = cancel {
                        if c.load(std::sync::atomic::Ordering::Relaxed) { break; }
                    }
                }
                let p_t = f32::from_f64(t as f64 / denom);
                provider.compute_jx_bsb(state);
                do_update(state, p_t);
            }
        }
        SBVariant::DSB => {
            for t in 0..n_iter {
                if t & 127 == 0 {
                    if let Some(c) = cancel {
                        if c.load(std::sync::atomic::Ordering::Relaxed) { break; }
                    }
                }
                let p_t = f32::from_f64(t as f64 / denom);
                provider.compute_jx_dsb(state);
                do_update(state, p_t);
            }
        }
    }

    state.extract_result()
}

/// Dispatch element-wise update: NEON on aarch64, scalar otherwise.
#[inline(always)]
fn do_update(state: &mut SBState<f32>, p_t: f32) {
    #[cfg(target_arch = "aarch64")]
    update_bsb_neon_dispatch(state, p_t);
    #[cfg(not(target_arch = "aarch64"))]
    update_bsb_scalar(state, p_t);
}


pub struct DenseOwnedProvider {
    pub j_flat: Vec<f32>,
}

impl MatVecProvider for DenseOwnedProvider {
    fn compute_jx_bsb(&mut self, s: &mut SBState<f32>) {
        let n = s.n;
        f32::matvec(&self.j_flat, &s.x, &mut s.jx, n, n);
    }
    fn compute_jx_dsb(&mut self, s: &mut SBState<f32>) {
        let n = s.n;
        compute_sign_x(s);
        f32::matvec(&self.j_flat, &s.sign_x, &mut s.jx, n, n);
    }
}


pub struct DenseBorrowedProvider<'a> {
    pub j_flat: &'a [f32],
}

impl MatVecProvider for DenseBorrowedProvider<'_> {
    fn compute_jx_bsb(&mut self, s: &mut SBState<f32>) {
        let n = s.n;
        f32::matvec(self.j_flat, &s.x, &mut s.jx, n, n);
    }
    fn compute_jx_dsb(&mut self, s: &mut SBState<f32>) {
        let n = s.n;
        compute_sign_x(s);
        f32::matvec(self.j_flat, &s.sign_x, &mut s.jx, n, n);
    }
}


pub struct CsrProvider<'a> {
    pub csr: &'a crate::sparse::CsrMatrix<f32>,
}

impl MatVecProvider for CsrProvider<'_> {
    fn compute_jx_bsb(&mut self, s: &mut SBState<f32>) {
        self.csr.spmv_best(&s.x, &mut s.jx);
    }
    fn compute_jx_dsb(&mut self, s: &mut SBState<f32>) {
        self.csr.spmv_sign_best(&s.x, &mut s.jx);
    }
}


pub struct SellCProvider<'a> {
    pub sell: &'a crate::sparse::SellCMatrix,
    pub csr: &'a crate::sparse::CsrMatrix<f32>,
    pub jx_perm: Vec<f32>,
    pub prev_sign: Vec<f32>,
    pub dsb_initialized: bool,
}

impl<'a> SellCProvider<'a> {
    pub fn new(
        sell: &'a crate::sparse::SellCMatrix,
        csr: &'a crate::sparse::CsrMatrix<f32>,
    ) -> Self {
        let n = sell.n_rows;
        SellCProvider {
            sell,
            csr,
            jx_perm: vec![0.0f32; sell.n_slices * 4],
            prev_sign: vec![0.0f32; n],
            dsb_initialized: false,
        }
    }
}

impl MatVecProvider for SellCProvider<'_> {
    fn compute_jx_bsb(&mut self, s: &mut SBState<f32>) {
        self.sell.spmv_best(&s.x, &mut self.jx_perm);
        self.sell.unpermute_into(&self.jx_perm, &mut s.jx);
    }

    fn compute_jx_dsb(&mut self, s: &mut SBState<f32>) {
        if !self.dsb_initialized {
            self.sell.spmv_sign_best(&s.x, &mut self.jx_perm);
            self.sell.unpermute_into(&self.jx_perm, &mut s.jx);
            for i in 0..s.n {
                self.prev_sign[i] = if s.x[i] >= 0.0 { 1.0 } else { -1.0 };
            }
            self.dsb_initialized = true;
        } else {
            incremental_dsb_update(self.csr, &s.x, &mut s.jx, &mut self.prev_sign);
        }
    }
}

/// Incremental DSB jx update: detect sign flips and apply sparse corrections.
/// For each spin j where sign(x[j]) != prev_sign[j]:
///   delta = new_sign - old_sign = 2 * new_sign (since old = -new)
///   jx[i] += J[j,i] * delta  for all neighbors i of j
/// Since J is symmetric (CSR row j = column j of J).
#[inline(never)]
fn incremental_dsb_update(
    csr: &crate::sparse::CsrMatrix<f32>,
    x: &[f32],
    jx: &mut [f32],
    prev_sign: &mut [f32],
) {
    let n = x.len();
    for j in 0..n {
        let new_sign = if x[j] >= 0.0 { 1.0f32 } else { -1.0f32 };
        if new_sign != prev_sign[j] {
            let delta = 2.0 * new_sign;
            let start = csr.row_ptr[j] as usize;
            let end = csr.row_ptr[j + 1] as usize;
            for k in start..end {
                let i = csr.col_idx[k] as usize;
                jx[i] += csr.values[k] * delta;
            }
            prev_sign[j] = new_sign;
        }
    }
}


/// Compute Ising energy from spins using the normalized CSR matrix.
/// h may be empty (treated as zero).
pub fn ising_energy_sparse(
    csr: &crate::sparse::CsrMatrix<f32>,
    spins: &[f32],
    h: &[f32],
) -> f64 {
    let n = spins.len();
    let has_h = h.len() == n;

    let mut js = vec![0.0f32; n];
    csr.spmv_best(spins, &mut js);

    let st_js: f64 = spins.iter().zip(js.iter())
        .map(|(&s, &v)| s as f64 * v as f64).sum();

    let ht_s: f64 = if has_h {
        h.iter().zip(spins.iter())
            .map(|(&hi, &si)| hi as f64 * si as f64).sum()
    } else {
        0.0
    };

    -st_js + ht_s
}


/// Greedy 1-opt + neighborhood 2-opt local search on a sparse Ising problem.
/// `h` may be empty (treated as zero). Improves `spins` in-place.
/// Returns total number of individual spin flips.
pub fn local_search_sparse(
    csr: &crate::sparse::CsrMatrix<f32>,
    spins: &mut [f32],
    h: &[f32],
    max_passes: usize,
) -> usize {
    let n = spins.len();
    let has_h = h.len() == n;

    for i in 0..n {
        if spins[i] >= 0.0 { spins[i] = 1.0; } else { spins[i] = -1.0; }
    }

    let mut js = vec![0.0f32; n];
    csr.spmv_best(spins, &mut js);

    let mut total_flips = 0;

    for _pass in 0..max_passes {
        let mut flips = 0;
        for i in 0..n {
            let h_i = if has_h { h[i] } else { 0.0 };
            let gain = -2.0 * spins[i] * (js[i] - h_i);
            if gain > 0.0 {
                let old_spin = spins[i];
                spins[i] = -old_spin;
                let start = csr.row_ptr[i] as usize;
                let end = csr.row_ptr[i + 1] as usize;
                for k in start..end {
                    let j = csr.col_idx[k] as usize;
                    js[j] += csr.values[k] * (-2.0 * old_spin);
                }
                flips += 1;
            }
        }
        total_flips += flips;
        if flips == 0 { break; }
    }

    for _pass in 0..max_passes {
        let mut flips = 0;
        for i in 0..n {
            let h_i = if has_h { h[i] } else { 0.0 };
            let start = csr.row_ptr[i] as usize;
            let end = csr.row_ptr[i + 1] as usize;
            for k in start..end {
                let j = csr.col_idx[k] as usize;
                if j <= i { continue; } // each pair once

                let h_j = if has_h { h[j] } else { 0.0 };
                let gain_i = -2.0 * spins[i] * (js[i] - h_i);
                let gain_j = -2.0 * spins[j] * (js[j] - h_j);
                let correction = 4.0 * csr.values[k] * spins[i] * spins[j];
                let gain = gain_i + gain_j + correction;

                if gain > 0.0 {
                    let old_si = spins[i];
                    let old_sj = spins[j];
                    spins[i] = -old_si;
                    spins[j] = -old_sj;

                    let si_start = csr.row_ptr[i] as usize;
                    let si_end = csr.row_ptr[i + 1] as usize;
                    for kk in si_start..si_end {
                        let nb = csr.col_idx[kk] as usize;
                        js[nb] += csr.values[kk] * (-2.0 * old_si);
                    }
                    let sj_start = csr.row_ptr[j] as usize;
                    let sj_end = csr.row_ptr[j + 1] as usize;
                    for kk in sj_start..sj_end {
                        let nb = csr.col_idx[kk] as usize;
                        js[nb] += csr.values[kk] * (-2.0 * old_sj);
                    }

                    flips += 1;
                }
            }
        }
        total_flips += flips * 2; // each 2-opt flip = 2 spin flips
        if flips == 0 { break; }
    }

    total_flips
}

/// Backward-compatible wrapper: 1-opt + 2-opt with h=0.
pub fn local_search_1opt_sparse(
    csr: &crate::sparse::CsrMatrix<f32>,
    spins: &mut [f32],
    max_passes: usize,
) -> usize {
    local_search_sparse(csr, spins, &[], max_passes)
}


pub fn ising_energy_dense(
    j_flat: &[f32],
    spins: &[f32],
    h: &[f32],
    n: usize,
) -> f64 {
    let has_h = h.len() == n;
    let mut js = vec![0.0f32; n];
    f32::matvec(j_flat, spins, &mut js, n, n);

    let st_js: f64 = spins.iter().zip(js.iter())
        .map(|(&s, &v)| s as f64 * v as f64).sum();

    let ht_s: f64 = if has_h {
        h.iter().zip(spins.iter())
            .map(|(&hi, &si)| hi as f64 * si as f64).sum()
    } else {
        0.0
    };

    -st_js + ht_s
}


/// Greedy 1-opt + neighborhood 2-opt local search on a dense Ising problem.
/// `h` may be empty (treated as zero). Improves `spins` in-place.
pub fn local_search_dense(
    j_flat: &[f32],
    spins: &mut [f32],
    h: &[f32],
    n: usize,
    max_passes: usize,
) -> usize {
    let has_h = h.len() == n;

    for i in 0..n {
        if spins[i] >= 0.0 { spins[i] = 1.0; } else { spins[i] = -1.0; }
    }

    let mut js = vec![0.0f32; n];
    f32::matvec(j_flat, spins, &mut js, n, n);

    let mut total_flips = 0;

    // 1-opt
    for _pass in 0..max_passes {
        let mut flips = 0;
        for i in 0..n {
            let h_i = if has_h { h[i] } else { 0.0 };
            let gain = -2.0 * spins[i] * (js[i] - h_i);
            if gain > 0.0 {
                let old_spin = spins[i];
                spins[i] = -old_spin;
                let delta = -2.0 * old_spin;
                let row = &j_flat[i * n..(i + 1) * n];
                for j in 0..n {
                    js[j] += row[j] * delta;
                }
                flips += 1;
            }
        }
        total_flips += flips;
        if flips == 0 { break; }
    }

    // 2-opt
    for _pass in 0..max_passes {
        let mut flips = 0;
        for i in 0..n {
            let h_i = if has_h { h[i] } else { 0.0 };
            for j in (i + 1)..n {
                let h_j = if has_h { h[j] } else { 0.0 };
                let gain_i = -2.0 * spins[i] * (js[i] - h_i);
                let gain_j = -2.0 * spins[j] * (js[j] - h_j);
                let j_ij = j_flat[i * n + j];
                let correction = 4.0 * j_ij * spins[i] * spins[j];
                let gain = gain_i + gain_j + correction;

                if gain > 0.0 {
                    let old_si = spins[i];
                    let old_sj = spins[j];
                    spins[i] = -old_si;
                    spins[j] = -old_sj;

                    let delta_i = -2.0 * old_si;
                    let row_i = &j_flat[i * n..(i + 1) * n];
                    for k in 0..n {
                        js[k] += row_i[k] * delta_i;
                    }
                    let delta_j = -2.0 * old_sj;
                    let row_j = &j_flat[j * n..(j + 1) * n];
                    for k in 0..n {
                        js[k] += row_j[k] * delta_j;
                    }

                    flips += 1;
                }
            }
        }
        total_flips += flips * 2;
        if flips == 0 { break; }
    }

    total_flips
}

