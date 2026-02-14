#!/usr/bin/env python3
"""
Generate fixed portfolio benchmark instances for reproducible testing.

Creates Gset-style text files in benchmarks/portfolio/ with deterministic seeds.
Small instances (N<=8) also get brute-force optimal solutions.

Usage:
    uv run python -m bifurcation_algos.generate_benchmarks
"""

import numpy as np
from pathlib import Path

try:
    from .portfolio import (
        PortfolioQUBO,
        write_portfolio_instance,
        write_portfolio_solution,
    )
except ImportError:
    from portfolio import (
        PortfolioQUBO,
        write_portfolio_instance,
        write_portfolio_solution,
    )


# Fixed benchmark configurations: (name, N, Ns, seed)
BENCHMARKS = [
    ("P4",   4,   2, 100),
    ("P8",   8,   4, 200),
    ("P20",  20,  4, 300),
    ("P64",  64,  4, 400),
    ("P128", 128, 4, 500),
    ("P256", 256, 4, 600),
]

# Default penalty weights (same as paper experiments)
C1, C2, C3 = 1.0, 2.0, 2.0

# Brute-force solutions for N <= this threshold
BRUTE_FORCE_THRESHOLD = 8


def generate_market_data(n_stocks, seed):
    """
    Generate deterministic synthetic market data.

    Same method as run_portfolio.generate_synthetic_market but with explicit seed.
    """
    rng = np.random.default_rng(seed)

    # Normalized VWAP deviations: balanced positive/negative
    delta_p = rng.normal(0, 0.03, size=n_stocks)

    # Correlation matrix via random factor model
    n_factors = min(5, n_stocks)
    factors = rng.normal(size=(n_stocks, n_factors))
    raw_corr = factors @ factors.T

    # Normalize to [0, 1]
    rmin, rmax = raw_corr.min(), raw_corr.max()
    if rmax > rmin:
        sigma = (raw_corr - rmin) / (rmax - rmin)
    else:
        sigma = np.zeros_like(raw_corr)
    np.fill_diagonal(sigma, 0.0)

    return delta_p, sigma


def main():
    out_dir = Path(__file__).resolve().parent.parent.parent / "benchmarks" / "portfolio"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating benchmarks in {out_dir}/")
    print(f"Penalty weights: c1={C1}, c2={C2}, c3={C3}")
    print()

    for name, N, Ns, seed in BENCHMARKS:
        print(f"  {name}: N={N}, Ns={Ns}, seed={seed} ... ", end="", flush=True)

        delta_p, sigma = generate_market_data(N, seed)
        instance_path = out_dir / f"{name}.txt"
        write_portfolio_instance(instance_path, delta_p, sigma, Ns, C1, C2, C3)

        n_long = np.sum(delta_p < 0)
        n_short = np.sum(delta_p > 0)
        print(f"wrote {instance_path.name} (long={n_long}, short={n_short})", end="")

        # Brute-force solution for small instances
        if N <= BRUTE_FORCE_THRESHOLD:
            qubo = PortfolioQUBO(delta_p, sigma, Ns, c1=C1, c2=C2, c3=C3)
            result = qubo.brute_force_solve()
            sol_path = out_dir / f"{name}_sol.txt"
            write_portfolio_solution(sol_path, result["binary"], result["energy"])
            feas = "feasible" if result["is_feasible"] else "INFEASIBLE"
            print(f", solution: energy={result['energy']:.4f} ({feas})", end="")

        print()

    print(f"\nDone. {len(BENCHMARKS)} benchmark instances generated.")


if __name__ == "__main__":
    main()
