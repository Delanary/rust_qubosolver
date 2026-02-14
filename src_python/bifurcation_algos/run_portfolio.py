#!/usr/bin/env python3
"""
Entrypoint for running portfolio optimization experiments with Simulated Bifurcation.
Uses synthetic market data to demonstrate the QUBO formulation from Tatsumura et al. (2023).
"""

import numpy as np
import matplotlib.pyplot as plt

try:
    from .simulated_bifurcation import BSB, DSB
    from .portfolio import PortfolioQUBO
except ImportError:
    from simulated_bifurcation import BSB, DSB
    from portfolio import PortfolioQUBO


def generate_synthetic_market(n_stocks=20, seed=42):
    """
    Generate synthetic stock data for testing portfolio optimization.

    Returns
    -------
    delta_p : ndarray, shape (N,)
        Normalized VWAP deviations (mix of positive and negative).
    sigma : ndarray, shape (N, N)
        Symmetric correlation matrix in [0, 1] with zero diagonal.
    """
    rng = np.random.default_rng(seed)

    # Random normalized deviations: roughly balanced positive/negative
    delta_p = rng.normal(0, 0.03, size=n_stocks)

    # Random correlation matrix: use random factor model for realistic structure
    n_factors = min(5, n_stocks)
    factors = rng.normal(size=(n_stocks, n_factors))
    raw_corr = factors @ factors.T
    # Normalize to [0, 1]
    rmin, rmax = raw_corr.min(), raw_corr.max()
    sigma = (raw_corr - rmin) / (rmax - rmin) if rmax > rmin else np.zeros_like(raw_corr)
    np.fill_diagonal(sigma, 0.0)

    return delta_p, sigma


def run_portfolio_experiment(n_stocks=20, n_select=4, c1=1.0, c2=2.0, c3=2.0,
                             n_iter=5000, dt=0.05, seed=42):
    """
    Run portfolio optimization on synthetic data with both BSB and DSB.
    """
    print(f"\n{'='*60}")
    print(f"Portfolio Optimization Experiment")
    print(f"  N={n_stocks} stocks, selecting Ns={n_select}")
    print(f"  c1={c1}, c2={c2}, c3={c3}")
    print(f"{'='*60}")

    delta_p, sigma = generate_synthetic_market(n_stocks, seed=seed)

    print(f"\nDelta_p (VWAP deviations):")
    print(f"  Range: [{delta_p.min():.4f}, {delta_p.max():.4f}]")
    n_long = np.sum(delta_p < 0)
    n_short = np.sum(delta_p > 0)
    print(f"  Long candidates: {n_long}, Short candidates: {n_short}")

    qubo = PortfolioQUBO(delta_p, sigma, n_select, c1=c1, c2=c2, c3=c3)

    # Solve with BSB
    print(f"\nRunning BSB (n_iter={n_iter}, dt={dt})...")
    result_bsb = qubo.solve(solver_cls=BSB, n_iter=n_iter, dt=dt, seed=seed)
    _print_result("BSB", result_bsb, delta_p)

    # Solve with DSB
    print(f"\nRunning DSB (n_iter={n_iter}, dt={dt})...")
    result_dsb = qubo.solve(solver_cls=DSB, n_iter=n_iter, dt=dt, seed=seed)
    _print_result("DSB", result_dsb, delta_p)

    # Demonstrate incremental update
    print(f"\n--- Incremental update (tick simulation) ---")
    rng = np.random.default_rng(seed + 1)
    new_delta_p = delta_p + rng.normal(0, 0.005, size=n_stocks)
    qubo.update_delta_p(new_delta_p)

    print(f"Updated delta_p, re-solving with BSB...")
    result_updated = qubo.solve(solver_cls=BSB, n_iter=n_iter, dt=dt, seed=seed + 1)
    _print_result("BSB (updated)", result_updated, new_delta_p)

    # Plot
    fig = plot_portfolio_results(delta_p, result_bsb, result_dsb, n_stocks, n_select)

    return fig, {"bsb": result_bsb, "dsb": result_dsb, "updated": result_updated}


def _print_result(label, result, delta_p):
    """Print formatted result."""
    print(f"\n  {label} Results:")
    print(f"    Selected: {result['selected']}")
    print(f"    Positions: ", end="")
    for idx, pos in result["positions"].items():
        dp = delta_p[idx]
        print(f"  #{idx}={pos}(dp={dp:+.4f})", end="")
    print()
    print(f"    QUBO energy: {result['energy']:.4f}")
    print(f"    N selected: {result['n_selected']}")
    print(f"    Feasible: {result['is_feasible']}")
    feas = result["feasibility"]
    print(f"    Cardinality OK: {feas['cardinality_ok']}, Delta deviation: {feas['delta_deviation']}")


def plot_portfolio_results(delta_p, result_bsb, result_dsb, N, Ns):
    """Create visualization of portfolio optimization results."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Portfolio Optimization (N={N}, Ns={Ns})", fontsize=16, fontweight="bold")

    # Plot 1: Delta_p values with selected stocks highlighted
    ax = axes[0, 0]
    colors_bsb = ["steelblue" if result_bsb["binary"][i] else "lightgray" for i in range(N)]
    ax.bar(range(N), delta_p, color=colors_bsb, edgecolor="black", linewidth=0.5)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Stock Index")
    ax.set_ylabel("Delta_p")
    ax.set_title(f"BSB Selection (energy={result_bsb['energy']:.2f})")
    ax.grid(True, alpha=0.3, axis="y")

    # Plot 2: DSB selection
    ax = axes[0, 1]
    colors_dsb = ["coral" if result_dsb["binary"][i] else "lightgray" for i in range(N)]
    ax.bar(range(N), delta_p, color=colors_dsb, edgecolor="black", linewidth=0.5)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Stock Index")
    ax.set_ylabel("Delta_p")
    ax.set_title(f"DSB Selection (energy={result_dsb['energy']:.2f})")
    ax.grid(True, alpha=0.3, axis="y")

    # Plot 3: Binary solution comparison
    ax = axes[1, 0]
    x_pos = np.arange(N)
    width = 0.35
    ax.bar(x_pos - width / 2, result_bsb["binary"], width, label="BSB", alpha=0.8, color="steelblue")
    ax.bar(x_pos + width / 2, result_dsb["binary"], width, label="DSB", alpha=0.8, color="coral")
    ax.set_xlabel("Stock Index")
    ax.set_ylabel("Selected (0/1)")
    ax.set_title("Stock Selection Comparison")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    # Plot 4: Feasibility summary
    ax = axes[1, 1]
    methods = ["BSB", "DSB"]
    energies = [result_bsb["energy"], result_dsb["energy"]]
    colors = ["steelblue", "coral"]
    bars = ax.bar(methods, energies, color=colors, alpha=0.8, edgecolor="black", linewidth=1.5)
    for bar, e, r in zip(bars, energies, [result_bsb, result_dsb]):
        feasible = "OK" if r["is_feasible"] else "VIOLATED"
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(),
                f"{e:.2f}\n({feasible})", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("QUBO Energy (lower = better)")
    ax.set_title("Objective Comparison")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    return fig


def main():
    """Main entrypoint."""
    print("=" * 60)
    print("Portfolio Optimization via Simulated Bifurcation")
    print("(Tatsumura et al. 2023)")
    print("=" * 60)

    # Small experiment for quick testing
    fig1, results1 = run_portfolio_experiment(
        n_stocks=20, n_select=4, c1=1.0, c2=2.0, c3=2.0,
        n_iter=5000, dt=0.05, seed=42,
    )

    # Larger experiment closer to paper (N=128)
    fig2, results2 = run_portfolio_experiment(
        n_stocks=128, n_select=4, c1=1.0, c2=2.0, c3=2.0,
        n_iter=10000, dt=0.05, seed=42,
    )

    plt.show()

    print(f"\n{'='*60}")
    print("Experiments completed!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
