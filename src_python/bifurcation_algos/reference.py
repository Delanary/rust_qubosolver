"""
Pure-Python reference implementations of BSB and DSB solvers.
These are not used in production benchmarks — use the Rust _core module instead.
"""

import numpy as np
from scipy.sparse import csr_matrix, issparse


class SBBase:
    """
    Base class for Simulated Bifurcation variants (BSB, DSB).
    """

    def __init__(self, J, h=None, n_iter=1000, dt=1.0, xi=None, seed=None):
        if seed is not None:
            np.random.seed(seed)

        if issparse(J):
            N = J.shape[0]
            density = J.nnz / (N * N) if N > 0 else 0
            if density > 0.5 or N <= 512:
                self.J = np.asarray(J.toarray(), dtype=float)
                self._J_sparse = False
            else:
                self.J = csr_matrix(J, dtype=float)
                self._J_sparse = True
        else:
            self.J = np.asarray(J, dtype=float)
            self._J_sparse = False

        self.N = self.J.shape[0]
        self.n_iter = n_iter
        self.dt = float(dt)
        self.delta = 1.0
        self.p = np.linspace(0.0, 1.0, self.n_iter)

        if h is not None:
            self.h = np.asarray(h, dtype=float).reshape(self.N, 1)
        else:
            self.h = np.zeros((self.N, 1))

        if xi is None:
            if self._J_sparse:
                j2_sum = self.J.power(2).sum()
            else:
                j2_sum = np.sum(self.J ** 2)
            self.xi = 0.5 * np.sqrt(self.N - 1) / np.sqrt(j2_sum) if j2_sum > 0 else 1.0
        else:
            self.xi = float(xi)

        self._dt_xi = self.dt * self.xi
        self._dt_delta = self.dt * self.delta

        self.x = 0.02 * (np.random.rand(self.N, 1) - 0.5)
        self.y = 0.02 * (np.random.rand(self.N, 1) - 0.5)

    def run(self, record_trajectory=False):
        if record_trajectory:
            traj = np.zeros((self.n_iter + 1, self.N))
            traj[0, :] = self.x[:, 0]

        for t in range(self.n_iter):
            self.update_step(t)
            if record_trajectory:
                traj[t + 1, :] = self.x[:, 0]

        if record_trajectory:
            return traj

    def update_step(self, t):
        raise NotImplementedError("Override update_step in subclass.")


class BSB(SBBase):
    """Ballistic Simulated Bifurcation."""

    def update_step(self, t):
        x = self.x
        y = self.y

        if self._J_sparse:
            Jx = self.J.dot(x)
        else:
            Jx = self.J @ x
        Jx -= self.h
        Jx *= self._dt_xi
        Jx -= (self.dt * (self.delta - self.p[t])) * x
        y += Jx

        x += self._dt_delta * y

        mask = np.abs(x) > 1.0
        if mask.any():
            x[mask] = np.sign(x[mask])
            y[mask] = 0.0


class DSB(SBBase):
    """Discrete Simulated Bifurcation."""

    def update_step(self, t):
        x = self.x
        y = self.y
        sign_x = np.sign(x)

        if self._J_sparse:
            Js = self.J.dot(sign_x)
        else:
            Js = self.J @ sign_x
        Js -= self.h
        Js *= self._dt_xi
        Js -= (self.dt * (self.delta - self.p[t])) * x
        y += Js

        x += self._dt_delta * y

        mask = np.abs(x) > 1.0
        if mask.any():
            x[mask] = np.sign(x[mask])
            y[mask] = 0.0
