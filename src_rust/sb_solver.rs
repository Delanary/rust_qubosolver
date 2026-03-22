use crate::simd_ops;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use std::ops::{Add, Mul, Neg, Sub};

// ── Float trait ────────────────────────────────────────────────────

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

// ── Solver types ───────────────────────────────────────────────────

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
    pub xi: Option<f64>,
    pub seed: u64,
}

impl Default for SBConfig {
    fn default() -> Self {
        SBConfig {
            variant: SBVariant::BSB,
            n_iter: 5000,
            dt: 0.05,
            delta: 1.0,
            xi: None,
            seed: 42,
        }
    }
}

pub struct SBResult<T> {
    pub spins: Vec<T>,
    pub x_final: Vec<T>,
}

// ── Shared solver state ─────────────────────────────────────────────
// Factored out so dense/borrowed/sparse solvers share update logic.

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
    pub fn new(j_f64: &[f64], h_f64: &[f64], n: usize, config: SBConfig) -> Self {
        assert_eq!(h_f64.len(), n);

        let h: Vec<T> = h_f64.iter().map(|&v| T::from_f64(v)).collect();

        let xi_f64 = config.xi.unwrap_or_else(|| {
            let j2_sum: f64 = j_f64.iter().map(|v| v * v).sum();
            if j2_sum > 0.0 {
                0.5 * ((n as f64 - 1.0).sqrt()) / j2_sum.sqrt()
            } else {
                1.0
            }
        });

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

// ── Element-wise update functions (Pass 2) ─────────────────────────
// Shared by all solver variants. jx must already be computed.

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

// ── SBSolver<T> — original solver with owned J ──────────────────────

pub struct SBSolver<T: Float> {
    j_flat: Vec<T>,  // N×N row-major (owned)
    pub state: SBState<T>,
}

impl<T: Float> SBSolver<T> {
    pub fn new(j_f64: &[f64], h_f64: &[f64], n: usize, config: SBConfig) -> Self {
        assert_eq!(j_f64.len(), n * n);
        let j_flat: Vec<T> = j_f64.iter().map(|&v| T::from_f64(v)).collect();
        let state = SBState::new(j_f64, h_f64, n, config);
        SBSolver { j_flat, state }
    }

    pub fn solve(&mut self) -> SBResult<T> {
        self.solve_with_cancel(None)
    }

    pub fn solve_with_cancel(
        &mut self,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> SBResult<T> {
        let n_iter = self.state.n_iter;
        let denom = if n_iter > 1 { (n_iter - 1) as f64 } else { 1.0 };

        match self.state.variant {
            SBVariant::BSB => {
                for t in 0..n_iter {
                    if t & 127 == 0 {
                        if let Some(c) = cancel {
                            if c.load(std::sync::atomic::Ordering::Relaxed) { break; }
                        }
                    }
                    let p_t = T::from_f64(t as f64 / denom);
                    self.step_bsb(p_t);
                }
            }
            SBVariant::DSB => {
                for t in 0..n_iter {
                    if t & 127 == 0 {
                        if let Some(c) = cancel {
                            if c.load(std::sync::atomic::Ordering::Relaxed) { break; }
                        }
                    }
                    let p_t = T::from_f64(t as f64 / denom);
                    self.step_dsb(p_t);
                }
            }
        }

        self.state.extract_result()
    }

    #[inline(always)]
    pub fn step_bsb(&mut self, p_t: T) {
        let n = self.state.n;
        T::matvec(&self.j_flat, &self.state.x, &mut self.state.jx, n, n);
        update_bsb_scalar(&mut self.state, p_t);
    }

    #[inline(always)]
    pub fn step_dsb(&mut self, p_t: T) {
        let n = self.state.n;
        compute_sign_x(&mut self.state);
        T::matvec(&self.j_flat, &self.state.sign_x, &mut self.state.jx, n, n);
        update_dsb_scalar(&mut self.state, p_t);
    }

    // ── Parallel variants (same as sequential for now; Accelerate is internally threaded)
    pub fn solve_parallel(&mut self) -> SBResult<T> {
        let n_iter = self.state.n_iter;
        let denom = if n_iter > 1 { (n_iter - 1) as f64 } else { 1.0 };
        match self.state.variant {
            SBVariant::BSB => {
                for t in 0..n_iter {
                    let p_t = T::from_f64(t as f64 / denom);
                    self.step_bsb(p_t);
                }
            }
            SBVariant::DSB => {
                for t in 0..n_iter {
                    let p_t = T::from_f64(t as f64 / denom);
                    self.step_dsb(p_t);
                }
            }
        }
        self.state.extract_result()
    }

    pub fn bench_matvec(&mut self, n_runs: usize) -> f64 {
        use std::time::Instant;
        let n = self.state.n;
        let start = Instant::now();
        for _ in 0..n_runs {
            T::matvec(&self.j_flat, &self.state.x, &mut self.state.jx, n, n);
            std::hint::black_box(self.state.jx[0]);
        }
        start.elapsed().as_secs_f64()
    }

    pub fn bench_matvec_par(&mut self, n_runs: usize) -> f64 {
        self.bench_matvec(n_runs)
    }
}

// ── SBSolverRef<'a, T> — borrowed J, shared across rayon seeds ────

pub struct SBSolverRef<'a, T: Float> {
    j_flat: &'a [T],    // borrowed, not owned
    pub state: SBState<T>,
}

impl<'a, T: Float> SBSolverRef<'a, T> {
    /// Create solver with a borrowed J matrix (already converted to type T).
    /// xi must be precomputed by the caller if j_f64 is not available.
    pub fn new(j: &'a [T], h_f64: &[f64], n: usize, j_f64_for_xi: &[f64], config: SBConfig) -> Self {
        assert_eq!(j.len(), n * n);
        let state = SBState::new(j_f64_for_xi, h_f64, n, config);
        SBSolverRef { j_flat: j, state }
    }

    pub fn solve(&mut self) -> SBResult<T> {
        let n_iter = self.state.n_iter;
        let denom = if n_iter > 1 { (n_iter - 1) as f64 } else { 1.0 };

        match self.state.variant {
            SBVariant::BSB => {
                for t in 0..n_iter {
                    let p_t = T::from_f64(t as f64 / denom);
                    let n = self.state.n;
                    T::matvec(self.j_flat, &self.state.x, &mut self.state.jx, n, n);
                    update_bsb_scalar(&mut self.state, p_t);
                }
            }
            SBVariant::DSB => {
                for t in 0..n_iter {
                    let p_t = T::from_f64(t as f64 / denom);
                    let n = self.state.n;
                    compute_sign_x(&mut self.state);
                    T::matvec(self.j_flat, &self.state.sign_x, &mut self.state.jx, n, n);
                    update_dsb_scalar(&mut self.state, p_t);
                }
            }
        }

        self.state.extract_result()
    }
}

// ── SBSolverSparse<'a, T> — borrowed CSR matrix ────────────────────

pub struct SBSolverSparse<'a, T: Float> {
    j_csr: &'a crate::sparse::CsrMatrix<T>,
    pub state: SBState<T>,
}

impl<'a, T: Float> SBSolverSparse<'a, T> {
    pub fn new(
        j_csr: &'a crate::sparse::CsrMatrix<T>,
        h_f64: &[f64],
        n: usize,
        j_f64_for_xi: &[f64],
        config: SBConfig,
    ) -> Self {
        assert_eq!(j_csr.n_rows, n);
        assert_eq!(j_csr.n_cols, n);
        let state = SBState::new(j_f64_for_xi, h_f64, n, config);
        SBSolverSparse { j_csr, state }
    }

    pub fn solve(&mut self) -> SBResult<T> {
        let n_iter = self.state.n_iter;
        let denom = if n_iter > 1 { (n_iter - 1) as f64 } else { 1.0 };

        match self.state.variant {
            SBVariant::BSB => {
                for t in 0..n_iter {
                    let p_t = T::from_f64(t as f64 / denom);
                    self.j_csr.spmv(&self.state.x, &mut self.state.jx);
                    update_bsb_scalar(&mut self.state, p_t);
                }
            }
            SBVariant::DSB => {
                for t in 0..n_iter {
                    let p_t = T::from_f64(t as f64 / denom);
                    compute_sign_x(&mut self.state);
                    self.j_csr.spmv(&self.state.sign_x, &mut self.state.jx);
                    update_dsb_scalar(&mut self.state, p_t);
                }
            }
        }

        self.state.extract_result()
    }

    /// Solve using NEON-optimized element-wise update (f32 only on aarch64).
    #[cfg(target_arch = "aarch64")]
    pub fn solve_neon(&mut self) -> SBResult<f32>
    where
        T: Into<f32> + From<f32>,
    {
        // Only available for f32 solver, handled at call site
        unimplemented!("solve_neon is specialized via SBSolverSparse<f32>")
    }
}

// Specialized f32 solve with NEON update for SBSolverSparse
#[cfg(target_arch = "aarch64")]
impl<'a> SBSolverSparse<'a, f32> {
    pub fn solve_with_neon_update(&mut self) -> SBResult<f32> {
        let n_iter = self.state.n_iter;
        let denom = if n_iter > 1 { (n_iter - 1) as f64 } else { 1.0 };

        match self.state.variant {
            SBVariant::BSB => {
                for t in 0..n_iter {
                    let p_t = f32::from_f64(t as f64 / denom);
                    // Use NEON-optimized SpMV (spmv_best) instead of scalar
                    self.j_csr.spmv_best(&self.state.x, &mut self.state.jx);
                    update_bsb_neon_dispatch(&mut self.state, p_t);
                }
            }
            SBVariant::DSB => {
                for t in 0..n_iter {
                    let p_t = f32::from_f64(t as f64 / denom);
                    compute_sign_x(&mut self.state);
                    self.j_csr.spmv_best(&self.state.sign_x, &mut self.state.jx);
                    update_bsb_neon_dispatch(&mut self.state, p_t);
                }
            }
        }

        self.state.extract_result()
    }
}

// ── 1-opt local search for MaxCut ────────────────────────────────────
//
// After SB converges, greedy 1-opt flips individual spins when it
// improves the cut. Gain from flipping spin i:
//   gain_i = -s_i * (J·s)_i
// If gain_i > 0, flip s_i and incrementally update J·s for neighbors.
// Cost per pass: O(N + nnz). Typically converges in 2-5 passes.

/// Greedy 1-opt local search for MaxCut on a sparse graph (CSR format).
/// Improves `spins` in-place. Returns the total number of flips made.
pub fn local_search_1opt_sparse(
    csr: &crate::sparse::CsrMatrix<f32>,
    spins: &mut [f32],
    max_passes: usize,
) -> usize {
    let n = spins.len();

    // Ensure all spins are ±1 (signum may produce 0 for x ≈ 0)
    for i in 0..n {
        if spins[i] >= 0.0 {
            spins[i] = 1.0;
        } else {
            spins[i] = -1.0;
        }
    }

    // Compute initial Js = J * spins
    let mut js = vec![0.0f32; n];
    csr.spmv_best(spins, &mut js);

    let mut total_flips = 0;

    for _pass in 0..max_passes {
        let mut flips = 0;

        for i in 0..n {
            let gain = -spins[i] * js[i];
            if gain > 0.0 {
                let old_spin = spins[i];
                spins[i] = -old_spin;

                // Incrementally update Js for all neighbors of i.
                // Since J is symmetric, J[j,i] = J[i,j] = csr.values[k].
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
        if flips == 0 {
            break;
        }
    }

    total_flips
}

// Also add NEON solve for SBSolverRef<f32> (dense + NEON update)
#[cfg(target_arch = "aarch64")]
impl<'a> SBSolverRef<'a, f32> {
    pub fn solve_with_neon_update(&mut self) -> SBResult<f32> {
        let n_iter = self.state.n_iter;
        let denom = if n_iter > 1 { (n_iter - 1) as f64 } else { 1.0 };

        match self.state.variant {
            SBVariant::BSB => {
                for t in 0..n_iter {
                    let p_t = f32::from_f64(t as f64 / denom);
                    let n = self.state.n;
                    f32::matvec(self.j_flat, &self.state.x, &mut self.state.jx, n, n);
                    update_bsb_neon_dispatch(&mut self.state, p_t);
                }
            }
            SBVariant::DSB => {
                for t in 0..n_iter {
                    let p_t = f32::from_f64(t as f64 / denom);
                    let n = self.state.n;
                    compute_sign_x(&mut self.state);
                    f32::matvec(self.j_flat, &self.state.sign_x, &mut self.state.jx, n, n);
                    update_bsb_neon_dispatch(&mut self.state, p_t);
                }
            }
        }

        self.state.extract_result()
    }
}
