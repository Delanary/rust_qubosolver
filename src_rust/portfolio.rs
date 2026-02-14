use std::io;
use std::path::Path;

pub struct PortfolioInstance {
    pub n: usize,
    pub n_select: usize,
    pub delta_p: Vec<f64>,
    pub sigma: Vec<f64>, // flat N×N, row-major
    pub c1: f64,
    pub c2: f64,
    pub c3: f64,
}

pub struct PortfolioSolution {
    pub binary: Vec<u8>,
    pub energy: f64,
}

pub struct IsingProblem {
    pub j: Vec<f64>, // flat N×N, row-major, zero diagonal
    pub h: Vec<f64>, // N
    pub n: usize,
}

impl PortfolioInstance {
    /// Parse a Gset-style portfolio benchmark file.
    pub fn from_file(path: &Path) -> io::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let mut lines = text.lines();

        // Line 1: N Ns M
        let header: Vec<&str> = lines.next().ok_or(io::Error::new(
            io::ErrorKind::InvalidData, "missing header",
        ))?.split_whitespace().collect();
        let n: usize = header[0].parse().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let n_select: usize = header[1].parse().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let m: usize = header[2].parse().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        // Line 2: c1 c2 c3
        let weights: Vec<&str> = lines.next().ok_or(io::Error::new(
            io::ErrorKind::InvalidData, "missing weights",
        ))?.split_whitespace().collect();
        let c1: f64 = weights[0].parse().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let c2: f64 = weights[1].parse().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let c3: f64 = weights[2].parse().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        // Next N lines: i delta_p_i (1-indexed)
        let mut delta_p = vec![0.0f64; n];
        for _ in 0..n {
            let parts: Vec<&str> = lines.next().ok_or(io::Error::new(
                io::ErrorKind::InvalidData, "missing delta_p line",
            ))?.split_whitespace().collect();
            let idx: usize = parts[0].parse::<usize>().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))? - 1;
            delta_p[idx] = parts[1].parse().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        }

        // Next M lines: i j sigma_ij (1-indexed, upper triangle)
        let mut sigma = vec![0.0f64; n * n];
        for _ in 0..m {
            let parts: Vec<&str> = lines.next().ok_or(io::Error::new(
                io::ErrorKind::InvalidData, "missing sigma line",
            ))?.split_whitespace().collect();
            let i: usize = parts[0].parse::<usize>().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))? - 1;
            let j: usize = parts[1].parse::<usize>().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))? - 1;
            let w: f64 = parts[2].parse().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            sigma[i * n + j] = w;
            sigma[j * n + i] = w;
        }

        Ok(PortfolioInstance { n, n_select, delta_p, sigma, c1, c2, c3 })
    }

    /// Build the full QUBO matrix Q (flat N×N).
    /// Q = Q_cost + Q_card + Q_delta
    pub fn build_qubo(&self) -> Vec<f64> {
        let n = self.n;
        let ns = self.n_select;
        let (c1, c2, c3) = (self.c1, self.c2, self.c3);

        let mut q = vec![0.0f64; n * n];

        for i in 0..n {
            for j in 0..n {
                let idx = i * n + j;
                if i == j {
                    // Q_cost diagonal + Q_card diagonal + Q_delta diagonal
                    let g_i = signum(self.delta_p[i]);
                    q[idx] = -c1 * self.delta_p[i].abs()
                           + c2 * (1.0 - 2.0 * ns as f64)
                           + c3 * g_i * g_i;
                } else {
                    // Q_cost off-diag + Q_card off-diag + Q_delta off-diag
                    let g_i = signum(self.delta_p[i]);
                    let g_j = signum(self.delta_p[j]);
                    q[idx] = self.sigma[idx]
                           + c2
                           + c3 * g_i * g_j;
                }
            }
        }

        q
    }

    /// Convert QUBO to Ising: J = -Q/2 (zero diag), h = row_sum(Q)/2
    pub fn to_ising(&self) -> IsingProblem {
        let n = self.n;
        let q = self.build_qubo();

        let mut j = vec![0.0f64; n * n];
        let mut h = vec![0.0f64; n];

        for i in 0..n {
            let mut row_sum = 0.0;
            for jj in 0..n {
                let idx = i * n + jj;
                row_sum += q[idx];
                if i != jj {
                    j[idx] = -q[idx] / 2.0;
                }
                // j[i*n+i] stays 0
            }
            h[i] = row_sum / 2.0;
        }

        IsingProblem { j, h, n }
    }

    /// Convert to normalized Ising (scale by max absolute value).
    pub fn to_normalized_ising(&self) -> IsingProblem {
        let mut ising = self.to_ising();

        let j_max = ising.j.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let h_max = ising.h.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let scale = j_max.max(h_max).max(1e-10);

        for v in ising.j.iter_mut() { *v /= scale; }
        for v in ising.h.iter_mut() { *v /= scale; }

        ising
    }

    /// Evaluate QUBO energy: E = b^T Q b (always f64).
    pub fn evaluate_qubo(&self, binary: &[u8]) -> f64 {
        let n = self.n;
        let q = self.build_qubo();
        let mut energy = 0.0;
        for i in 0..n {
            if binary[i] == 0 { continue; }
            for j in 0..n {
                if binary[j] == 0 { continue; }
                energy += q[i * n + j];
            }
        }
        energy
    }

    /// Check feasibility: (cardinality_ok, n_selected, delta_neutral_ok, delta_deviation)
    pub fn check_feasibility(&self, binary: &[u8]) -> (bool, usize, bool, i32) {
        let n_sel: usize = binary.iter().map(|&b| b as usize).sum();
        let delta_dev: i32 = self.delta_p.iter().zip(binary.iter())
            .map(|(&dp, &b)| signum(dp) as i32 * b as i32)
            .sum();

        (n_sel == self.n_select, n_sel, delta_dev == 0, delta_dev)
    }
}

impl PortfolioSolution {
    pub fn from_file(path: &Path) -> io::Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let mut lines = text.lines();

        let header: Vec<&str> = lines.next().ok_or(io::Error::new(
            io::ErrorKind::InvalidData, "missing header",
        ))?.split_whitespace().collect();
        let _n: usize = header[0].parse().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let energy: f64 = header[1].parse().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let binary: Vec<u8> = lines.next().ok_or(io::Error::new(
            io::ErrorKind::InvalidData, "missing binary vector",
        ))?.split_whitespace()
            .map(|s| s.parse::<u8>().map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)))
            .collect::<io::Result<Vec<_>>>()?;

        Ok(PortfolioSolution { binary, energy })
    }
}

/// Decode Ising spins to binary: b_i = (s_i + 1) / 2
pub fn decode_spins_f64(spins: &[f64]) -> Vec<u8> {
    spins.iter().map(|&s| if s > 0.0 { 1u8 } else { 0u8 }).collect()
}

pub fn decode_spins_f32(spins: &[f32]) -> Vec<u8> {
    spins.iter().map(|&s| if s > 0.0 { 1u8 } else { 0u8 }).collect()
}

fn signum(x: f64) -> f64 {
    if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 }
}
