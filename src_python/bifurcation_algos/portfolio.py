"""
Portfolio optimization via QUBO formulation and Simulated Bifurcation.

Implements the trading strategy from Tatsumura et al. (2023):
"Real-time Trading System based on Selections of Potentially Profitable,
Uncorrelated, and Balanced Stocks by NP-hard Combinatorial Optimization"

The strategy selects Ns stocks from an N-stock universe to:
  (i)   maximize expected returns (VWAP deviations)
  (ii)  minimize pairwise correlations (diversification)
  (iii) maintain delta-neutrality (equal longs and shorts)

The selection is formulated as QUBO, converted to an Ising problem,
and solved with Simulated Bifurcation (BSB/DSB).
"""

import numpy as np
from itertools import product as iter_product
from scipy.sparse import csr_matrix


def compute_delta_p(prices, vwap, base_prices):
    """
    Compute normalized price deviations from VWAP.

    delta_p_i = (p_i - VWAP_i) / pb_i

    Parameters
    ----------
    prices : array_like, shape (N,)
        Current mid-prices (average of best ask and best bid).
    vwap : array_like, shape (N,)
        Volume-weighted average prices.
    base_prices : array_like, shape (N,)
        Base (reference) prices for normalization.

    Returns
    -------
    delta_p : ndarray, shape (N,)
        Normalized deviations. Negative = long candidate, positive = short candidate.
    """
    prices = np.asarray(prices, dtype=float)
    vwap = np.asarray(vwap, dtype=float)
    base_prices = np.asarray(base_prices, dtype=float)
    return (prices - vwap) / base_prices


def compute_sigma_matrix(price_histories, vwap_histories, window=5):
    """
    Compute correlation factor matrix sigma_{i,j}.

    For each business day, the daily correlation between stocks i and j is:
        sigma_hat_{i,j} = sum_k (dp_i^k * dp_j^k) / (norm_i * norm_j)
    where dp_i^k = p_i^k - VWAP_i^k sampled at 1-second intervals.

    The final sigma_{i,j} is the average over the last `window` days,
    normalized to [0, 1].

    Parameters
    ----------
    price_histories : list of ndarray
        Each element is shape (T_k, N) — intraday prices for one day.
    vwap_histories : list of ndarray
        Each element is shape (T_k, N) — intraday VWAPs for one day.
    window : int
        Number of recent business days to average over.

    Returns
    -------
    sigma : ndarray, shape (N, N)
        Symmetric correlation matrix with values in [0, 1].
    """
    days = min(len(price_histories), window)
    if days == 0:
        raise ValueError("Need at least one day of price history")

    N = price_histories[0].shape[1]
    sigma_sum = np.zeros((N, N))

    for d in range(days):
        dp = np.asarray(price_histories[-days + d]) - np.asarray(vwap_histories[-days + d])
        # dp: shape (T_k, N), deviations at each second
        norms = np.sqrt(np.sum(dp ** 2, axis=0))
        norms = np.where(norms == 0, 1.0, norms)  # avoid division by zero
        # Normalized daily correlation
        sigma_hat = (dp.T @ dp) / np.outer(norms, norms)
        sigma_sum += sigma_hat

    sigma = sigma_sum / days

    # Normalize to [0, 1]
    smin, smax = sigma.min(), sigma.max()
    if smax > smin:
        sigma = (sigma - smin) / (smax - smin)
    else:
        sigma = np.zeros_like(sigma)

    np.fill_diagonal(sigma, 0.0)
    return sigma


class PortfolioQUBO:
    """
    QUBO formulation for portfolio stock selection (Tatsumura et al. 2023).

    The QUBO objective H_QUBO = H_cost + H_penalty selects Ns stocks
    from an N-stock universe.

    H_cost = sum_{i,j} Q^cost_{i,j} * b_i * b_j
        Q^cost_{i,i} = -c1 * |delta_p_i|       (maximize expected returns)
        Q^cost_{i,j} = sigma_{i,j}  (i != j)   (minimize correlations)

    H_penalty = c2 * (sum(b_i) - Ns)^2         (cardinality constraint)
              + c3 * (sum(sgn(dp_i)*b_i))^2     (delta-neutral constraint)

    Parameters
    ----------
    delta_p : array_like, shape (N,)
        Normalized VWAP deviations.
    sigma : array_like, shape (N, N)
        Correlation factor matrix.
    n_select : int
        Number of stocks to select (Ns).
    c1 : float
        Weight for expected return.
    c2 : float
        Weight for cardinality constraint penalty.
    c3 : float
        Weight for delta-neutral constraint penalty.
    """

    def __init__(self, delta_p, sigma, n_select, c1=1.0, c2=1.0, c3=1.0,
                 penalty_scaling="none"):
        self.delta_p = np.asarray(delta_p, dtype=float).ravel()
        self.sigma = np.asarray(sigma, dtype=float)
        self.N = len(self.delta_p)
        self.n_select = n_select
        self.c1 = float(c1)
        self.c2 = float(c2)
        self.c3 = float(c3)
        self.penalty_scaling = penalty_scaling

        # Compute effective penalty weights based on scaling mode.
        # "linear" scaling keeps h_card bounded as N grows by reducing c2/c3
        # proportionally to 2*Ns/N.
        if penalty_scaling == "linear":
            ratio = (2 * n_select) / self.N
            self._c2_eff = self.c2 * ratio
            self._c3_eff = self.c3 * ratio
        elif penalty_scaling == "sqrt":
            ratio = (2 * n_select) / self.N
            self._c2_eff = self.c2 * np.sqrt(ratio)
            self._c3_eff = self.c3 * np.sqrt(ratio)
        else:
            self._c2_eff = self.c2
            self._c3_eff = self.c3

        if self.sigma.shape != (self.N, self.N):
            raise ValueError(f"sigma shape {self.sigma.shape} doesn't match N={self.N}")

        # Cached Ising components (day/tick separation)
        self._J_day = None
        self._h_day = None
        self._J_tick = None
        self._h_tick = None

        # Build components
        self._build_day_components()
        self._build_tick_components()

    # ------------------------------------------------------------------
    # Day/tick separation (Eq. 6 and Appendix B)
    # ------------------------------------------------------------------

    def _build_day_components(self):
        """
        Compute Ising components from day-varying data (sigma matrix + cardinality penalty).

        The day-varying part of Q consists of:
        - Q_cost off-diagonal: sigma_{i,j}
        - Q_card: c2_eff * (sum(b) - Ns)^2

        Then converted to Ising via J = -Q/2, h = sum_j(Q_{ij})/2.
        """
        N = self.N
        Ns = self.n_select
        c2 = self._c2_eff

        # Cost: off-diagonal from sigma
        Q_day = self.sigma.copy()
        np.fill_diagonal(Q_day, 0.0)

        # Cardinality penalty: c2 * (sum(b) - Ns)^2
        # Expanded: c2 * [sum_ij b_i*b_j - 2*Ns*sum_i b_i + Ns^2]
        # In matrix form: Q_{ij} += c2 for all i,j; Q_{ii} += c2*(1-2*Ns) - c2 = -2*c2*Ns
        Q_day += c2
        np.fill_diagonal(Q_day, np.diag(Q_day) + c2 * (1 - 2 * Ns) - c2)
        # Simplification: diagonal gets c2*(1-2*Ns), off-diag gets +c2
        # But we already added c2 to everything (including diagonal), so subtract c2 from diagonal
        # and add the correct diagonal term. Let me redo this cleanly:

        # Actually let me build it cleanly from scratch
        Q_day = self.sigma.copy()
        np.fill_diagonal(Q_day, 0.0)  # cost off-diagonal only

        Q_card = c2 * np.ones((N, N))
        np.fill_diagonal(Q_card, c2 * (1 - 2 * Ns))

        Q_day = Q_day + Q_card

        # Convert to Ising: J = -Q/2 (zero diagonal), h = row_sum(Q)/2
        self._J_day = -Q_day / 2.0
        np.fill_diagonal(self._J_day, 0.0)
        self._h_day = Q_day.sum(axis=1) / 2.0

    def _build_tick_components(self):
        """
        Compute Ising components from tick-varying data (delta_p vector).

        The tick-varying part of Q consists of:
        - Q_cost diagonal: -c1 * |delta_p_i|
        - Q_delta: c3_eff * (sum(sgn(dp_i)*b_i))^2

        Then converted to Ising via J = -Q/2, h = sum_j(Q_{ij})/2.
        """
        N = self.N
        c1 = self.c1
        c3 = self._c3_eff
        dp = self.delta_p

        # Cost: diagonal term
        Q_tick = np.zeros((N, N))
        np.fill_diagonal(Q_tick, -c1 * np.abs(dp))

        # Delta-neutral penalty: c3 * (sum(sgn(dp_i)*b_i))^2
        # Let g_i = sgn(dp_i). Expanded: c3 * sum_ij g_i*g_j*b_i*b_j
        # For i=j: g_i^2 * b_i^2 = b_i (since g_i^2 = 1 for nonzero dp, b_i^2 = b_i)
        # For i!=j: g_i*g_j * b_i*b_j
        g = np.sign(dp).reshape(-1, 1)
        Q_delta = c3 * (g @ g.T)
        # Diagonal: g_i^2 = 1 for nonzero dp, 0 for dp=0 (from sign)
        # But b_i^2 = b_i, so diagonal should be c3 * g_i^2 = c3 (when dp != 0)
        np.fill_diagonal(Q_delta, c3 * (g.ravel() ** 2))

        Q_tick = Q_tick + Q_delta

        # Convert to Ising
        self._J_tick = -Q_tick / 2.0
        np.fill_diagonal(self._J_tick, 0.0)
        self._h_tick = Q_tick.sum(axis=1) / 2.0

    def update_delta_p(self, new_delta_p):
        """
        Update tick-varying data and recompute only tick Ising components.
        Day components (from sigma) are preserved.
        """
        self.delta_p = np.asarray(new_delta_p, dtype=float).ravel()
        if len(self.delta_p) != self.N:
            raise ValueError(f"new_delta_p length {len(self.delta_p)} doesn't match N={self.N}")
        self._build_tick_components()

    def update_sigma(self, new_sigma):
        """
        Update day-varying data and recompute only day Ising components.
        Tick components (from delta_p) are preserved.
        """
        self.sigma = np.asarray(new_sigma, dtype=float)
        if self.sigma.shape != (self.N, self.N):
            raise ValueError(f"sigma shape {self.sigma.shape} doesn't match N={self.N}")
        self._build_day_components()

    # ------------------------------------------------------------------
    # QUBO construction and Ising conversion
    # ------------------------------------------------------------------

    def build_qubo(self):
        """
        Construct the full N x N QUBO matrix Q.

        Returns
        -------
        Q : ndarray, shape (N, N)
            QUBO matrix such that H = sum_{i,j} Q_{i,j} * b_i * b_j.
        """
        N = self.N
        Ns = self.n_select
        c1 = self.c1
        c2 = self._c2_eff
        c3 = self._c3_eff
        dp = self.delta_p

        # Cost term (Eq. 3-4)
        Q_cost = self.sigma.copy()
        np.fill_diagonal(Q_cost, -c1 * np.abs(dp))

        # Cardinality penalty (Eq. 5, term 1): c2 * (sum(b) - Ns)^2
        Q_card = c2 * np.ones((N, N))
        np.fill_diagonal(Q_card, c2 * (1 - 2 * Ns))

        # Delta-neutral penalty (Eq. 5, term 2): c3 * (sum(sgn(dp)*b))^2
        g = np.sign(dp).reshape(-1, 1)
        Q_delta = c3 * (g @ g.T)
        np.fill_diagonal(Q_delta, c3 * (g.ravel() ** 2))

        return Q_cost + Q_card + Q_delta

    def get_ising(self):
        """
        Get combined Ising parameters J and h (day + tick components).

        Returns
        -------
        J : ndarray, shape (N, N)
            Coupling matrix (zero diagonal).
        h : ndarray, shape (N,)
            Bias vector.
        """
        J = self._J_day + self._J_tick
        h = self._h_day + self._h_tick
        return J, h

    def qubo_to_ising(self):
        """
        Convert full QUBO to Ising (for verification / non-incremental use).

        Standard transformation (Appendix A):
            s_i = 2*b_i - 1
            J_{i,j} = -Q_{i,j}/2  (i != j), J_{i,i} = 0
            h_i = sum_j Q_{i,j} / 2

        Returns
        -------
        J : ndarray, shape (N, N)
        h : ndarray, shape (N,)
        """
        Q = self.build_qubo()
        J = -Q / 2.0
        np.fill_diagonal(J, 0.0)
        h = Q.sum(axis=1) / 2.0
        return J, h

    # ------------------------------------------------------------------
    # Solver integration
    # ------------------------------------------------------------------

    def solve(self, solver_cls=None, normalization="joint", h_balance=1.0,
              **solver_kwargs):
        """
        Build Ising problem and solve with Simulated Bifurcation.

        Parameters
        ----------
        solver_cls : class, optional
            BSB or DSB (default: BSB, as used in the paper).
        normalization : str
            "joint"    : scale = max(|J|_max, |h|_max)  (original behavior)
            "separate" : J /= |J|_max, h /= (|h|_max * h_balance)
                         This downweights h relative to J, helping the solver
                         "see" the coupling at the cost of changing the landscape.
        h_balance : float
            Only used with normalization="separate". Higher values downweight h
            more, making couplings more visible. Default 1.0 (equal scaling).
        **solver_kwargs
            Passed to solver constructor (n_iter, dt, seed, xi, etc.).

        Returns
        -------
        result : dict
            'selected'    : list of selected stock indices
            'binary'      : ndarray of {0,1}^N
            'spins'       : ndarray of {-1,+1}^N
            'positions'   : dict mapping index -> 'long' or 'short'
            'energy'      : float, QUBO objective value
            'n_selected'  : int, actual number selected
            'is_feasible' : bool
            'feasibility' : dict with constraint details
            'diagnostics' : dict with h/J ratio and solver info
        """
        if solver_cls is None:
            from .simulated_bifurcation import BSB
            solver_cls = BSB

        J, h = self.get_ising()

        # Diagnostics (pre-normalization)
        J_max = float(np.abs(J).max()) if J.size > 0 else 0.0
        h_max = float(np.abs(h).max()) if h.size > 0 else 0.0

        # Normalize J and h for well-conditioned SB dynamics.
        if normalization == "separate":
            J_scale = max(J_max, 1e-10)
            h_scale = max(h_max, 1e-10) * h_balance
            J_norm = J / J_scale
            h_norm = h / h_scale
        else:  # "joint"
            scale = max(J_max, h_max, 1e-10)
            J_norm = J / scale
            h_norm = h / scale

        J_sparse = csr_matrix(J_norm)

        solver = solver_cls(J_sparse, h=h_norm, **solver_kwargs)
        solver.run()

        spins = np.sign(solver.x).ravel()
        binary = self.decode_spins(spins)
        energy = self.evaluate_qubo(binary)
        feasibility = self.check_feasibility(binary)

        selected = np.where(binary == 1)[0].tolist()
        positions = {}
        for idx in selected:
            positions[idx] = "long" if self.delta_p[idx] < 0 else "short"

        return {
            "selected": selected,
            "binary": binary,
            "spins": spins,
            "positions": positions,
            "energy": energy,
            "n_selected": int(binary.sum()),
            "is_feasible": feasibility["cardinality_ok"] and feasibility["delta_neutral_ok"],
            "feasibility": feasibility,
            "diagnostics": {
                "h_max": h_max,
                "J_max": J_max,
                "h_J_ratio": h_max / max(J_max, 1e-10),
                "xi": float(solver.xi),
                "normalization": normalization,
                "h_balance": h_balance,
                "penalty_scaling": self.penalty_scaling,
                "c2_eff": self._c2_eff,
                "c3_eff": self._c3_eff,
            },
        }

    def solve_rust(self, n_iter=5000, dt=0.05, seeds=range(10),
                   variant="BSB", normalization="joint", h_balance=1.0):
        """
        Solve using the Rust SB solver (parallel over seeds).

        Parameters
        ----------
        n_iter : int
        dt : float
        seeds : iterable of int
        variant : str, "BSB" or "DSB"
        normalization : str, "joint" or "separate"
        h_balance : float (only used with "separate")

        Returns
        -------
        list of dict, one per seed:
            'seed', 'binary', 'energy', 'n_selected', 'is_feasible',
            'cardinality_ok', 'delta_neutral_ok', 'delta_deviation'
        """
        from bifurcation_algos._core import sb_solve

        J, h = self.get_ising()

        # Normalize (same logic as solve())
        J_max = float(np.abs(J).max()) if J.size > 0 else 0.0
        h_max = float(np.abs(h).max()) if h.size > 0 else 0.0

        if normalization == "separate":
            J_scale = max(J_max, 1e-10)
            h_scale = max(h_max, 1e-10) * h_balance
            J_norm = J / J_scale
            h_norm = h / h_scale
        else:
            scale = max(J_max, h_max, 1e-10)
            J_norm = J / scale
            h_norm = h / scale

        seeds_arr = np.array(list(seeds), dtype=np.uint64)
        spins_2d, _ = sb_solve(
            J_norm.ravel().astype(np.float64),
            h_norm.astype(np.float64),
            self.N, variant, n_iter, dt, seeds_arr,
        )

        Q = self.build_qubo()
        results = []
        for i, seed in enumerate(seeds_arr):
            binary = (spins_2d[i] > 0).astype(int)
            energy = float(binary @ Q @ binary)
            feas = self.check_feasibility(binary)
            results.append({
                "seed": int(seed),
                "binary": binary,
                "energy": energy,
                "n_selected": int(binary.sum()),
                "is_feasible": feas["cardinality_ok"] and feas["delta_neutral_ok"],
                **feas,
            })
        return results

    @staticmethod
    def decode_spins(spins):
        """Convert Ising spins {-1,+1} to binary {0,1}: b_i = (s_i + 1) / 2."""
        return ((np.asarray(spins).ravel() + 1) / 2).astype(int)

    def evaluate_qubo(self, binary):
        """Evaluate the QUBO objective for a given binary vector."""
        b = np.asarray(binary, dtype=float).ravel()
        Q = self.build_qubo()
        return float(b @ Q @ b)

    def check_feasibility(self, binary):
        """
        Check whether the solution satisfies constraints.

        Returns
        -------
        dict with:
            'cardinality_ok'   : bool
            'n_selected'       : int
            'delta_deviation'  : int (sum of sgn(dp)*b, ideally 0)
            'delta_neutral_ok' : bool
        """
        b = np.asarray(binary, dtype=float).ravel()
        n_sel = int(b.sum())
        delta_dev = int(np.sign(self.delta_p) @ b)

        return {
            "cardinality_ok": n_sel == self.n_select,
            "n_selected": n_sel,
            "delta_deviation": delta_dev,
            "delta_neutral_ok": delta_dev == 0,
        }

    def brute_force_solve(self):
        """
        Find the global optimum by enumerating all 2^N binary vectors.

        Only practical for N <= ~20. Returns the same dict format as solve().
        """
        if self.N > 20:
            raise ValueError(f"Brute force not practical for N={self.N} (max 20)")

        Q = self.build_qubo()
        best_energy = float("inf")
        best_b = None

        for bits in iter_product([0, 1], repeat=self.N):
            b = np.array(bits, dtype=float)
            energy = float(b @ Q @ b)
            if energy < best_energy:
                best_energy = energy
                best_b = b.copy()

        binary = best_b.astype(int)
        spins = 2 * binary - 1
        feasibility = self.check_feasibility(binary)
        selected = np.where(binary == 1)[0].tolist()
        positions = {}
        for idx in selected:
            positions[idx] = "long" if self.delta_p[idx] < 0 else "short"

        return {
            "selected": selected,
            "binary": binary,
            "spins": spins,
            "positions": positions,
            "energy": best_energy,
            "n_selected": int(binary.sum()),
            "is_feasible": feasibility["cardinality_ok"] and feasibility["delta_neutral_ok"],
            "feasibility": feasibility,
        }


def write_portfolio_instance(filename, delta_p, sigma, n_select, c1=1.0, c2=2.0, c3=2.0):
    """
    Write a portfolio benchmark instance in Gset-style text format.

    Format:
        Line 1:    N  Ns  M   (N stocks, Ns to select, M upper-triangle sigma entries)
        Line 2:    c1  c2  c3
        Lines 3..N+2:  i  delta_p_i   (1-indexed)
        Lines N+3..end:  i  j  sigma_ij   (1-indexed, upper triangle, i < j)
    """
    delta_p = np.asarray(delta_p, dtype=float).ravel()
    sigma = np.asarray(sigma, dtype=float)
    N = len(delta_p)

    # Collect upper-triangle entries (i < j) where sigma > 0
    edges = []
    for i in range(N):
        for j in range(i + 1, N):
            if sigma[i, j] != 0.0:
                edges.append((i, j, sigma[i, j]))

    with open(filename, "w") as f:
        f.write(f"{N} {n_select} {len(edges)}\n")
        f.write(f"{c1} {c2} {c3}\n")
        for i in range(N):
            f.write(f"{i + 1} {delta_p[i]:.10f}\n")
        for i, j, w in edges:
            f.write(f"{i + 1} {j + 1} {w:.10f}\n")


def read_portfolio_instance(filename):
    """
    Read a portfolio benchmark instance from Gset-style text format.

    Returns
    -------
    delta_p : ndarray, shape (N,)
    sigma : ndarray, shape (N, N)
    n_select : int
    c1, c2, c3 : float
    """
    with open(filename, "r") as f:
        lines = f.readlines()

    N, n_select, M = (int(x) for x in lines[0].split())
    c1, c2, c3 = (float(x) for x in lines[1].split())

    delta_p = np.zeros(N)
    for k in range(N):
        parts = lines[2 + k].split()
        idx = int(parts[0]) - 1  # 1-indexed to 0-indexed
        delta_p[idx] = float(parts[1])

    sigma = np.zeros((N, N))
    for k in range(M):
        parts = lines[2 + N + k].split()
        i = int(parts[0]) - 1
        j = int(parts[1]) - 1
        w = float(parts[2])
        sigma[i, j] = w
        sigma[j, i] = w

    return delta_p, sigma, n_select, c1, c2, c3


def write_portfolio_solution(filename, binary, energy):
    """Write a brute-force solution file."""
    binary = np.asarray(binary, dtype=int).ravel()
    with open(filename, "w") as f:
        f.write(f"{len(binary)} {energy:.10f}\n")
        f.write(" ".join(str(b) for b in binary) + "\n")


def read_portfolio_solution(filename):
    """
    Read a solution file.

    Returns
    -------
    binary : ndarray of int, shape (N,)
    energy : float
    """
    with open(filename, "r") as f:
        lines = f.readlines()
    parts = lines[0].split()
    N = int(parts[0])
    energy = float(parts[1])
    binary = np.array([int(x) for x in lines[1].split()], dtype=int)
    if len(binary) != N:
        raise ValueError(f"Solution length {len(binary)} doesn't match N={N}")
    return binary, energy
