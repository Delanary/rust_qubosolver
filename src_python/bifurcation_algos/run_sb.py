#!/usr/bin/env python3
"""
Entrypoint for running Simulated Bifurcation experiments with visualization.
Inspired by SB_4_study.ipynb
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.sparse import coo_matrix

# Handle both relative and absolute imports
try:
    from .simulated_bifurcation import BSB, DSB, read_gset, maxcut_value
except ImportError:
    from simulated_bifurcation import BSB, DSB, read_gset, maxcut_value


def plot_comparison(traj_bsb, traj_dsb, cut_bsb, cut_dsb, N, title="Simulated Bifurcation Comparison"):
    """
    Create a comprehensive comparison plot between BSB and DSB algorithms.

    Parameters:
    -----------
    traj_bsb : array
        Trajectory from BSB solver
    traj_dsb : array
        Trajectory from DSB solver
    cut_bsb : float
        Max-Cut value from BSB
    cut_dsb : float
        Max-Cut value from DSB
    N : int
        Number of nodes
    title : str
        Plot title
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(title, fontsize=16, fontweight='bold')

    # Plot 1: DSB trajectory
    ax = axes[0, 0]
    for i in range(min(N, 10)):
        ax.plot(traj_dsb[:, i], alpha=0.7, label=f"x_{i}")
    ax.axhline(0, linestyle="--", color="black", linewidth=0.8)
    ax.axhline(1, linestyle=":", color="gray", linewidth=0.6)
    ax.axhline(-1, linestyle=":", color="gray", linewidth=0.6)
    ax.set_xlabel("Iteration", fontsize=11)
    ax.set_ylabel("x_i", fontsize=11)
    ax.set_title(f"DSB Dynamics (Cut = {cut_dsb:.1f})", fontsize=12, fontweight='bold')
    ax.legend(loc="upper right", ncol=2, fontsize=8)
    ax.grid(True, alpha=0.3)

    # Plot 2: BSB trajectory
    ax = axes[0, 1]
    for i in range(min(N, 10)):
        ax.plot(traj_bsb[:, i], alpha=0.7, label=f"x_{i}")
    ax.axhline(0, linestyle="--", color="black", linewidth=0.8)
    ax.axhline(1, linestyle=":", color="gray", linewidth=0.6)
    ax.axhline(-1, linestyle=":", color="gray", linewidth=0.6)
    ax.set_xlabel("Iteration", fontsize=11)
    ax.set_ylabel("x_i", fontsize=11)
    ax.set_title(f"BSB Dynamics (Cut = {cut_bsb:.1f})", fontsize=12, fontweight='bold')
    ax.legend(loc="upper right", ncol=2, fontsize=8)
    ax.grid(True, alpha=0.3)

    # Plot 3: Final spin configuration comparison
    ax = axes[1, 0]
    x_positions = np.arange(min(N, 20))
    width = 0.35

    final_dsb = np.sign(traj_dsb[-1, :min(N, 20)])
    final_bsb = np.sign(traj_bsb[-1, :min(N, 20)])

    ax.bar(x_positions - width/2, final_dsb, width, label='DSB', alpha=0.8, color='steelblue')
    ax.bar(x_positions + width/2, final_bsb, width, label='BSB', alpha=0.8, color='coral')
    ax.axhline(0, linestyle="--", color="black", linewidth=0.8)
    ax.set_xlabel("Node Index", fontsize=11)
    ax.set_ylabel("Spin Value", fontsize=11)
    ax.set_title("Final Spin Configuration (first 20 nodes)", fontsize=12, fontweight='bold')
    ax.set_xticks(x_positions)
    ax.set_ylim(-1.5, 1.5)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    # Plot 4: Cut value comparison bar chart
    ax = axes[1, 1]
    methods = ['DSB', 'BSB']
    cuts = [cut_dsb, cut_bsb]
    colors = ['steelblue', 'coral']
    bars = ax.bar(methods, cuts, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

    # Add value labels on bars
    for bar, cut in zip(bars, cuts):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{cut:.1f}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax.set_ylabel("Max-Cut Value", fontsize=11)
    ax.set_title("Algorithm Comparison", fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    return fig


def run_random_experiment(N=10, n_iter=100, dt=0.1, seed=None):
    """
    Run experiment on a random graph.

    Parameters:
    -----------
    N : int
        Number of nodes
    n_iter : int
        Number of iterations
    dt : float
        Time step
    seed : int
        Random seed for reproducibility
    """
    print(f"\n{'='*60}")
    print(f"Random Graph Experiment (N={N})")
    print(f"{'='*60}")

    rng = np.random.default_rng(seed or 0)

    # Generate random symmetric weight matrix
    W_upper = rng.integers(1, 10, size=(N, N))
    mask = rng.random((N, N)) < 0.5
    W = np.triu(W_upper * mask, 1)
    W = W + W.T
    J = -coo_matrix(W).tocsr()

    print("\nWeights matrix W:")
    print(W)

    # Run BSB
    print(f"\nRunning BSB (n_iter={n_iter}, dt={dt})...")
    bsb = BSB(J, n_iter=n_iter, dt=dt, seed=seed)
    traj_bsb = bsb.run(record_trajectory=True)
    x_bsb = np.sign(bsb.x)
    cut_bsb = maxcut_value(J, x_bsb)

    # Run DSB
    print(f"Running DSB (n_iter={n_iter}, dt={dt})...")
    dsb = DSB(J, n_iter=n_iter, dt=dt, seed=seed)
    traj_dsb = dsb.run(record_trajectory=True)
    x_dsb = np.sign(dsb.x)
    cut_dsb = maxcut_value(J, x_dsb)

    print("\nResults:")
    print(f"  BSB Max-Cut: {cut_bsb:.1f}")
    print(f"  DSB Max-Cut: {cut_dsb:.1f}")

    # Plot results
    fig = plot_comparison(traj_bsb, traj_dsb, cut_bsb, cut_dsb, N,
                         title=f"Random Graph (N={N}, iterations={n_iter})")

    return fig, {'bsb_cut': cut_bsb, 'dsb_cut': cut_dsb, 'N': N}


def run_gset_experiment(gset_file, n_iter=100000, dt=0.5, seed=None):
    """
    Run experiment on a Gset graph file.

    Parameters:
    -----------
    gset_file : str or Path
        Path to Gset file
    n_iter : int
        Number of iterations
    dt : float
        Time step
    seed : int
        Random seed for reproducibility
    """
    gset_path = Path(gset_file)

    if not gset_path.exists():
        print(f"Error: File {gset_path} not found!")
        return None, None

    print(f"\n{'='*60}")
    print(f"Gset Experiment: {gset_path.name}")
    print(f"{'='*60}")

    J = read_gset(gset_path)
    N = J.shape[0]
    print(f"Graph size: N = {N}")

    # Run BSB
    print(f"\nRunning BSB (n_iter={n_iter}, dt={dt})...")
    bsb = BSB(J, n_iter=n_iter, dt=dt, seed=seed)
    traj_bsb = bsb.run(record_trajectory=True)
    x_bsb = np.sign(bsb.x)
    cut_bsb = maxcut_value(J, x_bsb)

    # Run DSB
    print(f"Running DSB (n_iter={n_iter}, dt={dt})...")
    dsb = DSB(J, n_iter=n_iter, dt=dt, seed=seed)
    traj_dsb = dsb.run(record_trajectory=True)
    x_dsb = np.sign(dsb.x)
    cut_dsb = maxcut_value(J, x_dsb)

    print("\nResults:")
    print(f"  BSB Max-Cut: {cut_bsb:.1f}")
    print(f"  DSB Max-Cut: {cut_dsb:.1f}")

    # Plot results
    fig = plot_comparison(traj_bsb, traj_dsb, cut_bsb, cut_dsb, N,
                         title=f"Gset: {gset_path.name} (N={N}, iterations={n_iter})")

    return fig, {'bsb_cut': cut_bsb, 'dsb_cut': cut_dsb, 'N': N, 'file': str(gset_path)}


def main():
    """
    Main entrypoint - runs default experiments.
    """
    print("=" * 60)
    print("Simulated Bifurcation (SB) Algorithm Comparison")
    print("=" * 60)

    # Run random graph experiment
    fig1, results1 = run_random_experiment(N=10, n_iter=100, dt=0.1, seed=1)

    # Try to run Gset experiment if file exists
    gset_file = Path("Gset_num/G55.txt")
    if gset_file.exists():
        fig2, results2 = run_gset_experiment(gset_file, n_iter=100000, dt=0.5, seed=44)
    else:
        print(f"\n{'='*60}")
        print(f"Note: Gset file {gset_file} not found - skipping Gset experiment")
        print(f"{'='*60}")

    # Show all plots
    plt.show()

    print(f"\n{'='*60}")
    print("Experiments completed!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
