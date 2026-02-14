use crate::simd_ops;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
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

// ── Solver ─────────────────────────────────────────────────────────

pub struct SBSolver<T: Float> {
    n: usize,
    j_flat: Vec<T>,  // N×N row-major
    h: Vec<T>,       // N
    x: Vec<T>,       // N
    y: Vec<T>,       // N
    jx: Vec<T>,      // N, scratch for mat-vec result
    sign_x: Vec<T>,  // N, scratch for DSB
    dt_xi: T,
    dt_delta: T,
    dt: T,
    delta: T,
    n_iter: usize,
    variant: SBVariant,
}

impl<T: Float> SBSolver<T> {
    /// Create solver from Ising parameters (f64) and config.
    /// J and h are converted to type T.
    pub fn new(j_f64: &[f64], h_f64: &[f64], n: usize, config: SBConfig) -> Self {
        assert_eq!(j_f64.len(), n * n);
        assert_eq!(h_f64.len(), n);

        let j_flat: Vec<T> = j_f64.iter().map(|&v| T::from_f64(v)).collect();
        let h: Vec<T> = h_f64.iter().map(|&v| T::from_f64(v)).collect();

        // Compute xi from J if not provided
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

        // Init x, y with small random perturbations: 0.02 * (rand - 0.5)
        let mut rng = SmallRng::seed_from_u64(config.seed);
        let x: Vec<T> = (0..n).map(|_| T::from_f64(0.02 * (rng.random::<f64>() - 0.5))).collect();
        let y: Vec<T> = (0..n).map(|_| T::from_f64(0.02 * (rng.random::<f64>() - 0.5))).collect();
        let jx = vec![T::ZERO; n];
        let sign_x = vec![T::ZERO; n];

        SBSolver {
            n, j_flat, h, x, y, jx, sign_x,
            dt, delta, dt_xi, dt_delta,
            n_iter: config.n_iter,
            variant: config.variant,
        }
    }

    /// Run the full solver.
    pub fn solve(&mut self) -> SBResult<T> {
        let n_iter = self.n_iter;
        // p[t] = t / (n_iter - 1), matching np.linspace(0, 1, n_iter)
        let denom = if n_iter > 1 { (n_iter - 1) as f64 } else { 1.0 };

        match self.variant {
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

        let spins: Vec<T> = self.x.iter().map(|&v| signum(v)).collect();
        let x_final = self.x.clone();
        SBResult { spins, x_final }
    }

    /// Single BSB step. Two-pass: mat-vec first, then element-wise update.
    /// This matches the Python semantics where J @ x uses the full unchanged x.
    #[inline(always)]
    pub fn step_bsb(&mut self, p_t: T) {
        let n = self.n;
        let dt_xi = self.dt_xi;
        let dt_delta = self.dt_delta;
        let pump_coeff = self.dt * (self.delta - p_t);

        // Pass 1: compute Jx = J @ x (full mat-vec with unchanged x)
        for i in 0..n {
            let row = &self.j_flat[i * n..(i + 1) * n];
            self.jx[i] = T::dot(row, &self.x);
        }

        // Pass 2: update y, then x, then clip
        for i in 0..n {
            // y[i] += dt_xi * (Jx[i] - h[i]) - pump * x[i]
            self.y[i] = self.y[i] + dt_xi * (self.jx[i] - self.h[i]) - pump_coeff * self.x[i];

            // x[i] += dt_delta * y[i]
            self.x[i] = self.x[i] + dt_delta * self.y[i];

            // Saturation
            if self.x[i] > T::ONE {
                self.x[i] = T::ONE;
                self.y[i] = T::ZERO;
            } else if self.x[i] < T::NEG_ONE {
                self.x[i] = T::NEG_ONE;
                self.y[i] = T::ZERO;
            }
        }
    }

    /// Single DSB step. Uses sign(x) in the mat-vec.
    #[inline(always)]
    pub fn step_dsb(&mut self, p_t: T) {
        let n = self.n;
        let dt_xi = self.dt_xi;
        let dt_delta = self.dt_delta;
        let pump_coeff = self.dt * (self.delta - p_t);

        // Precompute sign(x) (DSB uses discretized spins)
        for i in 0..n {
            self.sign_x[i] = signum(self.x[i]);
        }

        // Pass 1: compute Js = J @ sign(x) (unchanged sign_x)
        for i in 0..n {
            let row = &self.j_flat[i * n..(i + 1) * n];
            self.jx[i] = T::dot(row, &self.sign_x);
        }

        // Pass 2: update y, x, clip
        for i in 0..n {
            self.y[i] = self.y[i] + dt_xi * (self.jx[i] - self.h[i]) - pump_coeff * self.x[i];
            self.x[i] = self.x[i] + dt_delta * self.y[i];

            if self.x[i] > T::ONE {
                self.x[i] = T::ONE;
                self.y[i] = T::ZERO;
            } else if self.x[i] < T::NEG_ONE {
                self.x[i] = T::NEG_ONE;
                self.y[i] = T::ZERO;
            }
        }
    }

    // ── Parallel variants ─────────────────────────────────────────

    /// Run the full solver with parallel mat-vec.
    pub fn solve_parallel(&mut self) -> SBResult<T> {
        let n_iter = self.n_iter;
        let denom = if n_iter > 1 { (n_iter - 1) as f64 } else { 1.0 };

        match self.variant {
            SBVariant::BSB => {
                for t in 0..n_iter {
                    let p_t = T::from_f64(t as f64 / denom);
                    self.step_bsb_par(p_t);
                }
            }
            SBVariant::DSB => {
                for t in 0..n_iter {
                    let p_t = T::from_f64(t as f64 / denom);
                    self.step_dsb_par(p_t);
                }
            }
        }

        let spins: Vec<T> = self.x.iter().map(|&v| signum(v)).collect();
        let x_final = self.x.clone();
        SBResult { spins, x_final }
    }

    /// BSB step with parallel mat-vec (Pass 1 uses rayon).
    pub fn step_bsb_par(&mut self, p_t: T) {
        let n = self.n;
        let dt_xi = self.dt_xi;
        let dt_delta = self.dt_delta;
        let pump_coeff = self.dt * (self.delta - p_t);

        // Pass 1: parallel mat-vec — split borrows to satisfy Rust
        let j_flat = &self.j_flat;
        let x = &self.x;
        self.jx.par_iter_mut().enumerate().for_each(|(i, jx_i)| {
            let row = &j_flat[i * n..(i + 1) * n];
            *jx_i = T::dot(row, x);
        });

        // Pass 2: sequential element-wise update (cheap, not worth parallelizing)
        for i in 0..n {
            self.y[i] = self.y[i] + dt_xi * (self.jx[i] - self.h[i]) - pump_coeff * self.x[i];
            self.x[i] = self.x[i] + dt_delta * self.y[i];

            if self.x[i] > T::ONE {
                self.x[i] = T::ONE;
                self.y[i] = T::ZERO;
            } else if self.x[i] < T::NEG_ONE {
                self.x[i] = T::NEG_ONE;
                self.y[i] = T::ZERO;
            }
        }
    }

    /// DSB step with parallel mat-vec.
    pub fn step_dsb_par(&mut self, p_t: T) {
        let n = self.n;
        let dt_xi = self.dt_xi;
        let dt_delta = self.dt_delta;
        let pump_coeff = self.dt * (self.delta - p_t);

        for i in 0..n {
            self.sign_x[i] = signum(self.x[i]);
        }

        // Pass 1: parallel mat-vec
        let j_flat = &self.j_flat;
        let sign_x = &self.sign_x;
        self.jx.par_iter_mut().enumerate().for_each(|(i, jx_i)| {
            let row = &j_flat[i * n..(i + 1) * n];
            *jx_i = T::dot(row, sign_x);
        });

        // Pass 2: sequential
        for i in 0..n {
            self.y[i] = self.y[i] + dt_xi * (self.jx[i] - self.h[i]) - pump_coeff * self.x[i];
            self.x[i] = self.x[i] + dt_delta * self.y[i];

            if self.x[i] > T::ONE {
                self.x[i] = T::ONE;
                self.y[i] = T::ZERO;
            } else if self.x[i] < T::NEG_ONE {
                self.x[i] = T::NEG_ONE;
                self.y[i] = T::ZERO;
            }
        }
    }
}

// ── Multi-seed parallel solve ─────────────────────────────────────

/// Run multiple seeds in parallel (one solver per thread), return all results.
/// Each result is (seed, spins_as_T, x_final_as_T).
pub fn solve_multi_seed_parallel<T: Float>(
    j_f64: &[f64],
    h_f64: &[f64],
    n: usize,
    variant: SBVariant,
    n_iter: usize,
    dt: f64,
    seeds: &[u64],
) -> Vec<(u64, Vec<T>, Vec<T>)> {
    seeds.par_iter().map(|&seed| {
        let config = SBConfig { variant, n_iter, dt, seed, ..Default::default() };
        let mut solver: SBSolver<T> = SBSolver::new(j_f64, h_f64, n, config);
        let result = solver.solve();
        (seed, result.spins, result.x_final)
    }).collect()
}
