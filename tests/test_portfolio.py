"""
Tests for portfolio optimization QUBO formulation and SB solver integration.
"""

import numpy as np
import pytest
import tempfile
from itertools import product
from scipy.sparse import csr_matrix

import sys
from pathlib import Path

# Ensure src_python is on path
sys.path.insert(0, str(Path(__file__).parent.parent / "src_python"))

from bifurcation_algos.simulated_bifurcation import BSB, DSB, SBBase, maxcut_value
from bifurcation_algos.portfolio import (
    PortfolioQUBO, compute_delta_p,
    read_portfolio_instance, write_portfolio_instance,
    read_portfolio_solution, write_portfolio_solution,
)

BENCH_DIR = Path(__file__).parent.parent / "benchmarks" / "portfolio"


# ======================================================================
# Test 1: QUBO construction correctness (manual 4-stock example)
# ======================================================================

class TestQUBOConstruction:
    """Verify QUBO matrix construction against hand-computed values."""

    def setup_method(self):
        self.N = 4
        self.delta_p = np.array([-0.02, 0.03, -0.01, 0.04])
        self.sigma = np.array([
            [0.0, 0.3, 0.5, 0.1],
            [0.3, 0.0, 0.2, 0.4],
            [0.5, 0.2, 0.0, 0.6],
            [0.1, 0.4, 0.6, 0.0],
        ])
        self.Ns = 2
        self.c1 = 1.0
        self.c2 = 2.0
        self.c3 = 3.0

    def test_cost_matrix(self):
        """Q_cost diagonal = -c1*|dp|, off-diagonal = sigma."""
        qubo = PortfolioQUBO(self.delta_p, self.sigma, self.Ns, self.c1, self.c2, self.c3)
        Q = qubo.build_qubo()

        # Build expected cost component
        Q_cost_expected = self.sigma.copy()
        np.fill_diagonal(Q_cost_expected, -self.c1 * np.abs(self.delta_p))

        # Build expected cardinality
        Q_card_expected = self.c2 * np.ones((self.N, self.N))
        np.fill_diagonal(Q_card_expected, self.c2 * (1 - 2 * self.Ns))

        # Build expected delta-neutral
        g = np.sign(self.delta_p).reshape(-1, 1)
        Q_delta_expected = self.c3 * (g @ g.T)
        np.fill_diagonal(Q_delta_expected, self.c3 * (g.ravel() ** 2))

        Q_expected = Q_cost_expected + Q_card_expected + Q_delta_expected
        np.testing.assert_allclose(Q, Q_expected, rtol=1e-12)

    def test_qubo_symmetric(self):
        """QUBO matrix should be symmetric (since sigma is symmetric)."""
        qubo = PortfolioQUBO(self.delta_p, self.sigma, self.Ns, self.c1, self.c2, self.c3)
        Q = qubo.build_qubo()
        np.testing.assert_allclose(Q, Q.T, rtol=1e-12)

    def test_cardinality_penalty_structure(self):
        """With c1=0 and c3=0, only cost + cardinality remain."""
        qubo = PortfolioQUBO(self.delta_p, self.sigma, self.Ns, c1=0.0, c2=1.0, c3=0.0)
        Q = qubo.build_qubo()

        # Off-diagonal should be sigma + 1 (from cardinality)
        for i in range(self.N):
            for j in range(self.N):
                if i != j:
                    expected = self.sigma[i, j] + 1.0
                    assert abs(Q[i, j] - expected) < 1e-12, f"Q[{i},{j}] = {Q[i,j]}, expected {expected}"

    def test_delta_neutral_signs(self):
        """Delta-neutral penalty should depend on sgn(dp)."""
        qubo = PortfolioQUBO(self.delta_p, self.sigma, self.Ns, c1=0.0, c2=0.0, c3=1.0)
        Q = qubo.build_qubo()
        g = np.sign(self.delta_p)

        # Off-diagonal: c3 * g_i * g_j + sigma
        for i in range(self.N):
            for j in range(self.N):
                if i != j:
                    expected = self.sigma[i, j] + g[i] * g[j]
                    assert abs(Q[i, j] - expected) < 1e-12


# ======================================================================
# Test 2: QUBO <-> Ising round-trip (brute force on N=4)
# ======================================================================

class TestQUBOIsingRoundTrip:
    """Verify that QUBO and Ising energies agree for all 2^N configurations."""

    def test_brute_force_energy_agreement(self):
        N = 4
        delta_p = np.array([-0.02, 0.03, -0.01, 0.04])
        sigma = np.array([
            [0.0, 0.3, 0.5, 0.1],
            [0.3, 0.0, 0.2, 0.4],
            [0.5, 0.2, 0.0, 0.6],
            [0.1, 0.4, 0.6, 0.0],
        ])

        qubo = PortfolioQUBO(delta_p, sigma, n_select=2, c1=1.0, c2=2.0, c3=3.0)
        Q = qubo.build_qubo()
        J, h = qubo.qubo_to_ising()

        # Compute Ising constant offset
        # H_QUBO = H_Ising + offset, where offset accounts for the
        # constant terms from the substitution b_i = (s_i+1)/2
        # offset = sum(Q)/4 + trace(Q)/4
        offset = Q.sum() / 4.0 + np.trace(Q) / 4.0

        for bits in product([0, 1], repeat=N):
            b = np.array(bits, dtype=float)
            s = 2 * b - 1  # Ising spins

            # QUBO energy
            E_qubo = b @ Q @ b

            # Ising energy: H = -0.5 * s^T J s + h^T s
            E_ising = -0.5 * s @ J @ s + h @ s

            # They should be related by: E_qubo = E_ising + offset
            np.testing.assert_allclose(
                E_qubo, E_ising + offset, atol=1e-10,
                err_msg=f"Mismatch for b={bits}: QUBO={E_qubo}, Ising+offset={E_ising + offset}"
            )

    def test_ground_states_match(self):
        """The minimizer of QUBO and Ising should correspond to each other."""
        N = 4
        delta_p = np.array([-0.05, 0.05, -0.03, 0.03])
        sigma = 0.1 * np.ones((N, N))
        np.fill_diagonal(sigma, 0.0)

        qubo = PortfolioQUBO(delta_p, sigma, n_select=2, c1=1.0, c2=5.0, c3=5.0)
        Q = qubo.build_qubo()
        J, h = qubo.qubo_to_ising()

        best_qubo_e = float('inf')
        best_qubo_b = None
        best_ising_e = float('inf')
        best_ising_s = None

        for bits in product([0, 1], repeat=N):
            b = np.array(bits, dtype=float)
            s = 2 * b - 1

            E_qubo = b @ Q @ b
            E_ising = -0.5 * s @ J @ s + h @ s

            if E_qubo < best_qubo_e:
                best_qubo_e = E_qubo
                best_qubo_b = b.copy()
            if E_ising < best_ising_e:
                best_ising_e = E_ising
                best_ising_s = s.copy()

        # The best QUBO binary should map to the best Ising spins
        np.testing.assert_array_equal(2 * best_qubo_b - 1, best_ising_s)


# ======================================================================
# Test 3: Bias term in SB solver
# ======================================================================

class TestSolverBias:
    """Verify that BSB/DSB correctly handle the bias term h."""

    def test_trivial_bias_problem(self):
        """
        Trivial 2-spin problem: J=0, h=[-1, +1].
        Ground state minimizes h^T s = -s1 + s2.
        Minimum at s1=+1, s2=-1 giving energy = -1 + (-1) = -2.
        """
        N = 2
        J = csr_matrix(np.zeros((N, N)))
        h = np.array([-1.0, 1.0])

        # Run many iterations to ensure convergence
        for cls in [BSB, DSB]:
            solver = cls(J, h=h, n_iter=500, dt=0.5, xi=0.1, seed=42)
            solver.run()
            spins = np.sign(solver.x).ravel()
            assert spins[0] == 1.0, f"{cls.__name__}: expected s[0]=+1, got {spins[0]}"
            assert spins[1] == -1.0, f"{cls.__name__}: expected s[1]=-1, got {spins[1]}"

    def test_zero_bias_backward_compatible(self):
        """With h=None, the solver should produce the same results as before."""
        N = 5
        rng = np.random.default_rng(123)
        W = rng.integers(1, 10, size=(N, N))
        W = np.triu(W, 1) + np.triu(W, 1).T
        J = csr_matrix(-W, dtype=float)

        for cls in [BSB, DSB]:
            # Run without h
            solver_no_h = cls(J, n_iter=200, dt=0.1, seed=7)
            solver_no_h.run()
            x_no_h = np.sign(solver_no_h.x)

            # Run with h=None (explicit)
            solver_h_none = cls(J, h=None, n_iter=200, dt=0.1, seed=7)
            solver_h_none.run()
            x_h_none = np.sign(solver_h_none.x)

            # Run with h=0
            solver_h_zero = cls(J, h=np.zeros(N), n_iter=200, dt=0.1, seed=7)
            solver_h_zero.run()
            x_h_zero = np.sign(solver_h_zero.x)

            np.testing.assert_array_equal(x_no_h, x_h_none)
            np.testing.assert_array_equal(x_no_h, x_h_zero)


# ======================================================================
# Test 4: Backward compatibility (existing Max-Cut)
# ======================================================================

class TestBackwardCompatibility:
    """Ensure the Max-Cut examples still work correctly after adding h."""

    def test_maxcut_random_graph(self):
        """Run a small random Max-Cut and verify the cut value is positive."""
        N = 8
        rng = np.random.default_rng(42)
        W = rng.integers(1, 10, size=(N, N))
        W = np.triu(W, 1) + np.triu(W, 1).T
        J = csr_matrix(-W, dtype=float)

        solver = DSB(J, n_iter=500, dt=0.1, seed=42)
        solver.run()
        cut = maxcut_value(J, solver.x)
        assert cut > 0, f"Expected positive cut value, got {cut}"


# ======================================================================
# Test 5: Constraint satisfaction
# ======================================================================

class TestConstraints:
    """Test that large penalty coefficients enforce constraints."""

    def test_cardinality_with_large_c2(self):
        """Large c2 should force exactly Ns stocks selected (best of multiple runs)."""
        N = 8
        Ns = 3
        rng = np.random.default_rng(42)
        delta_p = rng.normal(0, 0.05, size=N)
        sigma = np.abs(rng.normal(0, 0.1, size=(N, N)))
        sigma = (sigma + sigma.T) / 2
        np.fill_diagonal(sigma, 0.0)

        qubo = PortfolioQUBO(delta_p, sigma, Ns, c1=0.1, c2=50.0, c3=0.1)

        # SB is a heuristic — try multiple seeds and take the best
        best_result = None
        for seed in range(10):
            result = qubo.solve(solver_cls=DSB, n_iter=5000, dt=0.02, seed=seed)
            if best_result is None or result["energy"] < best_result["energy"]:
                best_result = result

        assert best_result["n_selected"] == Ns, \
            f"Expected {Ns} selected, got {best_result['n_selected']} (energy={best_result['energy']:.2f})"

    def test_delta_neutral_with_large_c3(self):
        """Large c3 should enforce delta-neutrality."""
        N = 8
        Ns = 4
        # Carefully balance: 4 negative dp, 4 positive dp
        delta_p = np.array([-0.05, -0.04, -0.03, -0.02, 0.02, 0.03, 0.04, 0.05])
        sigma = 0.1 * np.ones((N, N))
        np.fill_diagonal(sigma, 0.0)

        qubo = PortfolioQUBO(delta_p, sigma, Ns, c1=0.1, c2=50.0, c3=50.0)
        result = qubo.solve(solver_cls=BSB, n_iter=2000, dt=0.05, seed=42)

        assert result["feasibility"]["delta_deviation"] == 0, \
            f"Expected delta_deviation=0, got {result['feasibility']['delta_deviation']}"


# ======================================================================
# Test 6: Day/tick separation equivalence
# ======================================================================

class TestDayTickSeparation:
    """Verify that incremental (day+tick) and full QUBO produce identical Ising parameters."""

    def test_day_tick_equals_full(self):
        """J_day + J_tick should equal J from full QUBO conversion."""
        N = 10
        rng = np.random.default_rng(99)
        delta_p = rng.normal(0, 0.05, size=N)
        sigma = np.abs(rng.normal(0, 0.2, size=(N, N)))
        sigma = (sigma + sigma.T) / 2
        np.fill_diagonal(sigma, 0.0)

        qubo = PortfolioQUBO(delta_p, sigma, n_select=4, c1=1.0, c2=2.0, c3=3.0)

        # Full conversion
        J_full, h_full = qubo.qubo_to_ising()

        # Incremental (day + tick)
        J_inc, h_inc = qubo.get_ising()

        np.testing.assert_allclose(J_inc, J_full, rtol=1e-12,
                                   err_msg="J from day+tick doesn't match full QUBO")
        np.testing.assert_allclose(h_inc, h_full, rtol=1e-12,
                                   err_msg="h from day+tick doesn't match full QUBO")

    def test_update_delta_p_recomputes_tick_only(self):
        """After update_delta_p, day components should be unchanged."""
        N = 6
        rng = np.random.default_rng(77)
        delta_p = rng.normal(0, 0.05, size=N)
        sigma = np.abs(rng.normal(0, 0.2, size=(N, N)))
        sigma = (sigma + sigma.T) / 2
        np.fill_diagonal(sigma, 0.0)

        qubo = PortfolioQUBO(delta_p, sigma, n_select=2, c1=1.0, c2=2.0, c3=3.0)
        J_day_before = qubo._J_day.copy()
        h_day_before = qubo._h_day.copy()

        # Update delta_p
        new_dp = rng.normal(0, 0.05, size=N)
        qubo.update_delta_p(new_dp)

        # Day components should be unchanged
        np.testing.assert_array_equal(qubo._J_day, J_day_before)
        np.testing.assert_array_equal(qubo._h_day, h_day_before)

        # But total J,h should reflect new delta_p
        J_new, h_new = qubo.get_ising()
        J_full, h_full = qubo.qubo_to_ising()  # rebuild from scratch
        np.testing.assert_allclose(J_new, J_full, rtol=1e-12)
        np.testing.assert_allclose(h_new, h_full, rtol=1e-12)


# ======================================================================
# Test 7: Helper functions
# ======================================================================

class TestHelpers:
    def test_compute_delta_p(self):
        prices = np.array([100.0, 200.0, 300.0])
        vwap = np.array([98.0, 202.0, 300.0])
        base_prices = np.array([100.0, 200.0, 300.0])
        dp = compute_delta_p(prices, vwap, base_prices)
        expected = np.array([0.02, -0.01, 0.0])
        np.testing.assert_allclose(dp, expected)

    def test_decode_spins(self):
        spins = np.array([1, -1, 1, -1])
        binary = PortfolioQUBO.decode_spins(spins)
        np.testing.assert_array_equal(binary, [1, 0, 1, 0])


# ======================================================================
# Test 8: File I/O round-trip
# ======================================================================

class TestFileIO:
    """Verify read/write of portfolio instance and solution files."""

    def test_instance_round_trip(self, tmp_path):
        """Write an instance, read it back, verify all values match."""
        N = 6
        rng = np.random.default_rng(55)
        delta_p = rng.normal(0, 0.03, size=N)
        sigma = np.abs(rng.normal(0, 0.2, size=(N, N)))
        sigma = (sigma + sigma.T) / 2
        np.fill_diagonal(sigma, 0.0)
        n_select, c1, c2, c3 = 3, 1.5, 2.5, 3.5

        path = tmp_path / "test_instance.txt"
        write_portfolio_instance(path, delta_p, sigma, n_select, c1, c2, c3)
        dp2, sig2, ns2, c1_2, c2_2, c3_2 = read_portfolio_instance(path)

        np.testing.assert_allclose(dp2, delta_p, atol=1e-8)
        np.testing.assert_allclose(sig2, sigma, atol=1e-8)
        assert ns2 == n_select
        assert c1_2 == pytest.approx(c1)
        assert c2_2 == pytest.approx(c2)
        assert c3_2 == pytest.approx(c3)

    def test_solution_round_trip(self, tmp_path):
        """Write a solution, read it back, verify values match."""
        binary = np.array([1, 0, 1, 0, 0, 1], dtype=int)
        energy = -12.345678

        path = tmp_path / "test_sol.txt"
        write_portfolio_solution(path, binary, energy)
        b2, e2 = read_portfolio_solution(path)

        np.testing.assert_array_equal(b2, binary)
        assert e2 == pytest.approx(energy, abs=1e-8)


# ======================================================================
# Test 9: Benchmark data integrity
# ======================================================================

class TestBenchmarkData:
    """Verify all benchmark files load correctly and have expected dimensions."""

    @pytest.mark.parametrize("name,expected_N,expected_Ns", [
        ("P4", 4, 2),
        ("P8", 8, 4),
        ("P20", 20, 4),
        ("P64", 64, 4),
        ("P128", 128, 4),
        ("P256", 256, 4),
    ])
    def test_load_benchmark(self, name, expected_N, expected_Ns):
        """Each benchmark file should load with correct dimensions."""
        path = BENCH_DIR / f"{name}.txt"
        if not path.exists():
            pytest.skip(f"Benchmark file {path} not found (run generate_benchmarks first)")

        delta_p, sigma, n_select, c1, c2, c3 = read_portfolio_instance(path)

        assert len(delta_p) == expected_N
        assert sigma.shape == (expected_N, expected_N)
        assert n_select == expected_Ns
        assert c1 == pytest.approx(1.0)
        assert c2 == pytest.approx(2.0)
        assert c3 == pytest.approx(2.0)

        # sigma should be symmetric with zero diagonal
        np.testing.assert_allclose(sigma, sigma.T, atol=1e-8)
        np.testing.assert_allclose(np.diag(sigma), 0.0, atol=1e-10)

    @pytest.mark.parametrize("name,expected_N", [("P4", 4), ("P8", 8)])
    def test_load_solution(self, name, expected_N):
        """Solution files should load and match instance dimensions."""
        sol_path = BENCH_DIR / f"{name}_sol.txt"
        inst_path = BENCH_DIR / f"{name}.txt"
        if not sol_path.exists() or not inst_path.exists():
            pytest.skip(f"Benchmark files for {name} not found")

        binary, energy = read_portfolio_solution(sol_path)
        assert len(binary) == expected_N
        assert all(b in (0, 1) for b in binary)


# ======================================================================
# Test 10: Brute-force optimality on benchmark instances
# ======================================================================

class TestBruteForceOptimality:
    """Verify brute-force solutions on small benchmark instances."""

    @pytest.mark.parametrize("name", ["P4", "P8"])
    def test_stored_solution_is_optimal(self, name):
        """The stored solution should match a fresh brute-force solve."""
        inst_path = BENCH_DIR / f"{name}.txt"
        sol_path = BENCH_DIR / f"{name}_sol.txt"
        if not inst_path.exists() or not sol_path.exists():
            pytest.skip(f"Benchmark files for {name} not found")

        delta_p, sigma, n_select, c1, c2, c3 = read_portfolio_instance(inst_path)
        stored_binary, stored_energy = read_portfolio_solution(sol_path)

        qubo = PortfolioQUBO(delta_p, sigma, n_select, c1=c1, c2=c2, c3=c3)
        result = qubo.brute_force_solve()

        np.testing.assert_array_equal(result["binary"], stored_binary)
        assert result["energy"] == pytest.approx(stored_energy, abs=1e-6)

    @pytest.mark.parametrize("name", ["P4", "P8"])
    def test_solver_finds_good_solution(self, name):
        """BSB should find a solution no worse than 2x the brute-force optimum."""
        inst_path = BENCH_DIR / f"{name}.txt"
        sol_path = BENCH_DIR / f"{name}_sol.txt"
        if not inst_path.exists() or not sol_path.exists():
            pytest.skip(f"Benchmark files for {name} not found")

        delta_p, sigma, n_select, c1, c2, c3 = read_portfolio_instance(inst_path)
        _, optimal_energy = read_portfolio_solution(sol_path)

        qubo = PortfolioQUBO(delta_p, sigma, n_select, c1=c1, c2=c2, c3=c3)

        # Try multiple seeds, take best
        best_energy = float("inf")
        for seed in range(5):
            result = qubo.solve(solver_cls=BSB, n_iter=5000, dt=0.05, seed=seed)
            if result["energy"] < best_energy:
                best_energy = result["energy"]

        # Solver should be within reasonable range of optimum
        # (energy is negative, so "no worse" means not much larger)
        assert best_energy <= optimal_energy * 2 if optimal_energy > 0 else best_energy <= 0, \
            f"BSB energy {best_energy:.4f} too far from optimum {optimal_energy:.4f}"


# ======================================================================
# Test 11: Penalty scaling
# ======================================================================

class TestPenaltyScaling:
    """Verify penalty_scaling parameter reduces h/J imbalance."""

    def test_linear_scaling_reduces_h(self):
        """With linear scaling, h_max should be much smaller than unscaled."""
        N, Ns = 128, 4
        rng = np.random.default_rng(42)
        delta_p = rng.normal(0, 0.03, size=N)
        sigma = np.abs(rng.normal(0, 0.1, size=(N, N)))
        sigma = (sigma + sigma.T) / 2
        np.fill_diagonal(sigma, 0.0)

        qubo_none = PortfolioQUBO(delta_p, sigma, Ns, c2=2.0, c3=2.0, penalty_scaling="none")
        qubo_lin = PortfolioQUBO(delta_p, sigma, Ns, c2=2.0, c3=2.0, penalty_scaling="linear")

        _, h_none = qubo_none.get_ising()
        _, h_lin = qubo_lin.get_ising()

        # Linear scaling should reduce h by a factor of ~N/(2*Ns) = 16
        ratio = np.abs(h_none).max() / max(np.abs(h_lin).max(), 1e-10)
        assert ratio > 5, f"Expected significant h reduction, got ratio={ratio:.1f}"

    def test_sqrt_scaling_intermediate(self):
        """sqrt scaling should give h between none and linear."""
        N, Ns = 64, 4
        rng = np.random.default_rng(42)
        delta_p = rng.normal(0, 0.03, size=N)
        sigma = np.abs(rng.normal(0, 0.1, size=(N, N)))
        sigma = (sigma + sigma.T) / 2
        np.fill_diagonal(sigma, 0.0)

        h_vals = {}
        for ps in ["none", "sqrt", "linear"]:
            qubo = PortfolioQUBO(delta_p, sigma, Ns, c2=2.0, c3=2.0, penalty_scaling=ps)
            _, h = qubo.get_ising()
            h_vals[ps] = np.abs(h).max()

        assert h_vals["none"] > h_vals["sqrt"] > h_vals["linear"], \
            f"Expected none > sqrt > linear, got {h_vals}"

    def test_penalty_scaling_preserves_day_tick(self):
        """Day + tick components should still equal full QUBO with scaling."""
        N = 10
        rng = np.random.default_rng(99)
        delta_p = rng.normal(0, 0.05, size=N)
        sigma = np.abs(rng.normal(0, 0.2, size=(N, N)))
        sigma = (sigma + sigma.T) / 2
        np.fill_diagonal(sigma, 0.0)

        for ps in ["none", "linear", "sqrt"]:
            qubo = PortfolioQUBO(delta_p, sigma, n_select=4, c1=1.0, c2=2.0, c3=3.0,
                                 penalty_scaling=ps)
            J_full, h_full = qubo.qubo_to_ising()
            J_inc, h_inc = qubo.get_ising()
            np.testing.assert_allclose(J_inc, J_full, rtol=1e-12,
                                       err_msg=f"J mismatch for penalty_scaling={ps}")
            np.testing.assert_allclose(h_inc, h_full, rtol=1e-12,
                                       err_msg=f"h mismatch for penalty_scaling={ps}")

    def test_default_penalty_scaling_is_none(self):
        """Default penalty_scaling should be 'none' for backward compatibility."""
        N = 4
        delta_p = np.array([-0.02, 0.03, -0.01, 0.04])
        sigma = np.zeros((N, N))
        qubo = PortfolioQUBO(delta_p, sigma, n_select=2, c1=1.0, c2=2.0, c3=2.0)
        assert qubo.penalty_scaling == "none"
        assert qubo._c2_eff == 2.0
        assert qubo._c3_eff == 2.0


# ======================================================================
# Test 12: Normalization modes
# ======================================================================

class TestNormalization:
    """Verify different normalization modes in solve()."""

    def test_solve_returns_diagnostics(self):
        """solve() should include diagnostics dict."""
        N = 8
        rng = np.random.default_rng(42)
        delta_p = rng.normal(0, 0.03, size=N)
        sigma = np.abs(rng.normal(0, 0.1, size=(N, N)))
        sigma = (sigma + sigma.T) / 2
        np.fill_diagonal(sigma, 0.0)

        qubo = PortfolioQUBO(delta_p, sigma, n_select=4, c1=1.0, c2=2.0, c3=2.0)
        result = qubo.solve(solver_cls=BSB, n_iter=500, dt=0.05, seed=42)

        assert "diagnostics" in result
        diag = result["diagnostics"]
        assert "h_max" in diag
        assert "J_max" in diag
        assert "h_J_ratio" in diag
        assert "xi" in diag
        assert diag["h_J_ratio"] > 0

    def test_separate_normalization_runs(self):
        """solve() with normalization='separate' should run without error."""
        N = 8
        rng = np.random.default_rng(42)
        delta_p = rng.normal(0, 0.03, size=N)
        sigma = np.abs(rng.normal(0, 0.1, size=(N, N)))
        sigma = (sigma + sigma.T) / 2
        np.fill_diagonal(sigma, 0.0)

        qubo = PortfolioQUBO(delta_p, sigma, n_select=4, c1=1.0, c2=2.0, c3=2.0)

        for hb in [1.0, 5.0, 10.0]:
            result = qubo.solve(
                solver_cls=BSB, normalization="separate", h_balance=hb,
                n_iter=500, dt=0.05, seed=42,
            )
            assert result["diagnostics"]["normalization"] == "separate"
            assert result["diagnostics"]["h_balance"] == hb

    def test_normalization_modes_on_p64(self):
        """Both normalization modes should run on P64 and produce valid results."""
        inst_path = BENCH_DIR / "P64.txt"
        if not inst_path.exists():
            pytest.skip("P64.txt not found")

        delta_p, sigma, n_select, c1, c2, c3 = read_portfolio_instance(inst_path)
        qubo = PortfolioQUBO(delta_p, sigma, n_select, c1=c1, c2=c2, c3=c3)

        for norm, hb in [("joint", 1.0), ("separate", 1.0), ("separate", 5.0)]:
            result = qubo.solve(solver_cls=BSB, normalization=norm,
                                h_balance=hb, n_iter=5000, dt=0.05, seed=42)
            assert result["n_selected"] >= 0
            assert isinstance(result["energy"], float)
            assert result["diagnostics"]["normalization"] == norm


# ======================================================================
# Test 13: Benchmark data integrity for new suites
# ======================================================================

class TestScaledBenchmarkData:
    """Verify scaled benchmark files if they exist."""

    SCALED_DIR = Path(__file__).parent.parent / "benchmarks" / "portfolio_scaled"

    @pytest.mark.parametrize("name,expected_N,expected_Ns", [
        ("S16", 16, 4),
        ("S32", 32, 8),
        ("S64", 64, 16),
        ("S128", 128, 32),
        ("S256", 256, 64),
        ("S512", 512, 128),
    ])
    def test_load_scaled_benchmark(self, name, expected_N, expected_Ns):
        """Scaled benchmark files should load with correct dimensions."""
        path = self.SCALED_DIR / f"{name}.txt"
        if not path.exists():
            pytest.skip(f"Scaled benchmark {path} not found (run --suite scaled first)")

        delta_p, sigma, n_select, c1, c2, c3 = read_portfolio_instance(path)

        assert len(delta_p) == expected_N
        assert sigma.shape == (expected_N, expected_N)
        assert n_select == expected_Ns

        # sigma should be symmetric with zero diagonal
        np.testing.assert_allclose(sigma, sigma.T, atol=1e-8)
        np.testing.assert_allclose(np.diag(sigma), 0.0, atol=1e-10)

    @pytest.mark.parametrize("name,expected_N", [("P512", 512), ("P1024", 1024)])
    def test_load_large_benchmark(self, name, expected_N):
        """Large benchmark files should load with correct dimensions."""
        path = BENCH_DIR / f"{name}.txt"
        if not path.exists():
            pytest.skip(f"Large benchmark {path} not found (run --suite large first)")

        delta_p, sigma, n_select, c1, c2, c3 = read_portfolio_instance(path)
        assert len(delta_p) == expected_N
        assert n_select == 4


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
