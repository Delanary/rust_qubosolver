#!/usr/bin/env python3
"""
Systematic parameter sweep for portfolio QUBO optimization.

Evaluates combinations of penalty scaling, normalization, solver parameters,
and Ns/N ratios to find configurations that produce feasible solutions
at large N.

Usage:
    uv run python -m bifurcation_algos.sweep_portfolio --preset quick
    uv run python -m bifurcation_algos.sweep_portfolio --preset full --output results.csv
    uv run python -m bifurcation_algos.sweep_portfolio --instances P64 P128 --n-seeds 20
"""

import argparse
import csv
import time
import sys
from dataclasses import dataclass, field, asdict
from itertools import product as iter_product
from pathlib import Path

import numpy as np

try:
    from .simulated_bifurcation import BSB, DSB
    from .portfolio import PortfolioQUBO, read_portfolio_instance
    from .generate_benchmarks import generate_market_data, BENCHMARKS, BENCHMARKS_LARGE, BENCHMARKS_SCALED
except ImportError:
    from simulated_bifurcation import BSB, DSB
    from portfolio import PortfolioQUBO, read_portfolio_instance
    from generate_benchmarks import generate_market_data, BENCHMARKS, BENCHMARKS_LARGE, BENCHMARKS_SCALED


# All known benchmarks by name -> (N, Ns, seed)
ALL_BENCHMARKS = {}
for name, N, Ns, seed in BENCHMARKS + BENCHMARKS_LARGE:
    ALL_BENCHMARKS[name] = (N, Ns, seed, "portfolio")
for name, N, Ns, seed in BENCHMARKS_SCALED:
    ALL_BENCHMARKS[name] = (N, Ns, seed, "portfolio_scaled")

SOLVER_MAP = {"BSB": BSB, "DSB": DSB}

RESULT_FIELDS = [
    "instance", "N", "Ns", "penalty_scaling", "normalization", "h_balance",
    "c2_override", "c3_override",
    "dt", "n_iter", "solver", "seed",
    "energy", "n_selected", "is_feasible", "delta_deviation",
    "wall_time_ms", "h_max", "J_max", "h_J_ratio", "xi",
]


def load_or_generate(name):
    """Load a benchmark from file, or generate it on the fly."""
    if name not in ALL_BENCHMARKS:
        raise ValueError(f"Unknown benchmark: {name}. Known: {sorted(ALL_BENCHMARKS)}")

    N, Ns, seed, suite = ALL_BENCHMARKS[name]

    # Try loading from file first
    base_dir = Path(__file__).resolve().parent.parent.parent / "benchmarks" / suite
    inst_path = base_dir / f"{name}.txt"
    if inst_path.exists():
        delta_p, sigma, n_select, c1, c2, c3 = read_portfolio_instance(inst_path)
        return delta_p, sigma, n_select, c1, c2, c3

    # Generate on the fly
    delta_p, sigma = generate_market_data(N, seed)
    return delta_p, sigma, Ns, 1.0, 2.0, 2.0


def run_single(delta_p, sigma, n_select, c1, c2, c3,
               penalty_scaling, normalization, h_balance,
               dt, n_iter, solver_name, seed):
    """Run a single solver configuration and return a result dict."""
    qubo = PortfolioQUBO(delta_p, sigma, n_select,
                         c1=c1, c2=c2, c3=c3,
                         penalty_scaling=penalty_scaling)

    solver_cls = SOLVER_MAP[solver_name]

    t0 = time.perf_counter()
    result = qubo.solve(
        solver_cls=solver_cls,
        normalization=normalization,
        h_balance=h_balance,
        n_iter=n_iter, dt=dt, seed=seed,
    )
    wall_ms = (time.perf_counter() - t0) * 1000

    diag = result["diagnostics"]
    feas = result["feasibility"]

    return {
        "energy": result["energy"],
        "n_selected": result["n_selected"],
        "is_feasible": result["is_feasible"],
        "delta_deviation": feas["delta_deviation"],
        "wall_time_ms": round(wall_ms, 2),
        "h_max": round(diag["h_max"], 4),
        "J_max": round(diag["J_max"], 4),
        "h_J_ratio": round(diag["h_J_ratio"], 2),
        "xi": round(diag["xi"], 6),
    }


def run_sweep(instances, penalty_scalings, normalizations, h_balances,
              c2_overrides, c3_overrides,
              dts, n_iters, solver_variants, n_seeds,
              verbose=True):
    """
    Run full parameter sweep and return list of result dicts.
    """
    results = []
    configs = list(iter_product(
        instances, penalty_scalings, normalizations, h_balances,
        c2_overrides, c3_overrides,
        dts, n_iters, solver_variants,
    ))

    # Filter invalid combos: h_balance > 1 only matters for "separate" normalization
    configs = [
        c for c in configs
        if not (c[2] != "separate" and c[3] != 1.0)
    ]

    total = len(configs) * n_seeds
    done = 0

    if verbose:
        print(f"Sweep: {len(configs)} configs x {n_seeds} seeds = {total} runs")
        print()

    for (inst, ps, norm, hb, c2_ov, c3_ov, dt, ni, sv) in configs:
        delta_p, sigma, n_select, c1, c2_file, c3_file = load_or_generate(inst)
        N = len(delta_p)
        Ns = n_select

        # Apply c2/c3 overrides (None means use file value)
        c2 = c2_ov if c2_ov is not None else c2_file
        c3 = c3_ov if c3_ov is not None else c3_file

        n_feasible = 0
        best_energy = float("inf")

        for seed in range(n_seeds):
            r = run_single(delta_p, sigma, n_select, c1, c2, c3,
                           ps, norm, hb, dt, ni, sv, seed)

            row = {
                "instance": inst, "N": N, "Ns": Ns,
                "penalty_scaling": ps, "normalization": norm,
                "h_balance": hb, "c2_override": c2, "c3_override": c3,
                "dt": dt, "n_iter": ni, "solver": sv, "seed": seed,
                **r,
            }
            results.append(row)

            if r["is_feasible"]:
                n_feasible += 1
            if r["energy"] < best_energy:
                best_energy = r["energy"]

            done += 1

        if verbose:
            feas_pct = 100 * n_feasible / n_seeds
            label = f"{inst} ps={ps} norm={norm} hb={hb} c2={c2} c3={c3} dt={dt} ni={ni} {sv}"
            status = f"feas={feas_pct:5.1f}%  best_E={best_energy:10.2f}"
            print(f"  [{done:4d}/{total}] {label:70s} {status}")

    return results


def write_csv(results, path):
    """Write results to CSV file."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k, "") for k in RESULT_FIELDS})
    print(f"\nWrote {len(results)} rows to {path}")


def print_summary(results):
    """Print summary table grouped by configuration."""
    from collections import defaultdict

    groups = defaultdict(list)
    for r in results:
        key = (r["instance"], r["penalty_scaling"], r["normalization"],
               r["h_balance"], r["c2_override"], r["c3_override"],
               r["dt"], r["n_iter"], r["solver"])
        groups[key].append(r)

    print(f"\n{'='*120}")
    print(f"{'Instance':>8} {'PS':>6} {'Norm':>8} {'hb':>4} {'c2':>5} {'c3':>5} "
          f"{'dt':>5} {'niter':>6} {'Slv':>3} | "
          f"{'Feas%':>6} {'BestE':>10} {'MeanE':>10} {'h/J':>6} {'xi':>8}")
    print(f"{'-'*120}")

    # Sort by instance name (natural order), then by feasibility rate descending
    sorted_keys = sorted(groups.keys(), key=lambda k: (k[0], -_feas_rate(groups[k])))

    for key in sorted_keys:
        runs = groups[key]
        inst, ps, norm, hb, c2, c3, dt, ni, sv = key

        n_feas = sum(1 for r in runs if r["is_feasible"])
        feas_pct = 100 * n_feas / len(runs)
        energies = [r["energy"] for r in runs]
        best_e = min(energies)
        mean_e = np.mean(energies)
        h_j = runs[0]["h_J_ratio"]
        xi = runs[0]["xi"]

        print(f"{inst:>8} {ps:>6} {norm:>8} {hb:>4.0f} {c2:>5.2f} {c3:>5.2f} "
              f"{dt:>5.2f} {ni:>6} {sv:>3} | "
              f"{feas_pct:>5.1f}% {best_e:>10.2f} {mean_e:>10.2f} {h_j:>6.1f} {xi:>8.4f}")

    print(f"{'='*120}")


def _feas_rate(runs):
    return sum(1 for r in runs if r["is_feasible"]) / len(runs)


# ---- Preset configurations ----

def preset_quick():
    """Quick sweep: focused on the key levers, ~200 runs."""
    return dict(
        instances=["P20", "P64", "P128"],
        penalty_scalings=["none", "linear"],
        normalizations=["joint", "separate"],
        h_balances=[1.0, 5.0, 10.0],
        c2_overrides=[None],
        c3_overrides=[None],
        dts=[0.05],
        n_iters=[5000, 10000],
        solver_variants=["BSB"],
        n_seeds=10,
    )


def preset_full():
    """Full sweep: comprehensive parameter exploration."""
    return dict(
        instances=["P8", "P20", "P64", "P128", "P256",
                    "S64", "S128", "S256"],
        penalty_scalings=["none", "linear", "sqrt"],
        normalizations=["joint", "separate"],
        h_balances=[1.0, 2.0, 5.0, 10.0, 20.0],
        c2_overrides=[None],
        c3_overrides=[None],
        dts=[0.02, 0.05],
        n_iters=[5000, 10000, 20000],
        solver_variants=["BSB", "DSB"],
        n_seeds=20,
    )


def preset_c2_sweep():
    """Sweep over c2 values to find the sweet spot for large N."""
    return dict(
        instances=["P64", "P128"],
        penalty_scalings=["none"],
        normalizations=["joint"],
        h_balances=[1.0],
        c2_overrides=[0.05, 0.1, 0.2, 0.5, 1.0, 2.0],
        c3_overrides=[0.05, 0.1, 0.2, 0.5, 1.0, 2.0],
        dts=[0.05],
        n_iters=[10000],
        solver_variants=["BSB"],
        n_seeds=20,
    )


PRESETS = {
    "quick": preset_quick,
    "full": preset_full,
    "c2_sweep": preset_c2_sweep,
}


def main():
    parser = argparse.ArgumentParser(
        description="Parameter sweep for portfolio QUBO optimization."
    )
    parser.add_argument("--preset", choices=list(PRESETS.keys()),
                        help="Use a preset configuration")
    parser.add_argument("--output", "-o", default="sweep_results.csv",
                        help="Output CSV path (default: sweep_results.csv)")
    parser.add_argument("--instances", nargs="+",
                        help="Override instance list")
    parser.add_argument("--n-seeds", type=int,
                        help="Override number of seeds")
    parser.add_argument("--n-iters", nargs="+", type=int,
                        help="Override iteration counts")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress per-config output")
    args = parser.parse_args()

    if args.preset:
        config = PRESETS[args.preset]()
    else:
        config = preset_quick()

    # Apply overrides
    if args.instances:
        config["instances"] = args.instances
    if args.n_seeds:
        config["n_seeds"] = args.n_seeds
    if args.n_iters:
        config["n_iters"] = args.n_iters

    print(f"Available instances: {sorted(ALL_BENCHMARKS.keys())}")
    print(f"Selected instances: {config['instances']}")
    print()

    results = run_sweep(**config, verbose=not args.quiet)
    write_csv(results, args.output)
    print_summary(results)


if __name__ == "__main__":
    main()
