"""
Simulated Bifurcation package for combinatorial optimization.
Includes SB solvers (BSB/DSB), Max-Cut utilities, and portfolio optimization (QUBO).
"""

from .simulated_bifurcation import (
    read_gset,
    maxcut_value,
    GSET_BEST_KNOWN,
    gset_benchmark,
    print_gset_results,
    make_heterogeneous_tasks,
)

from .reference import BSB, DSB, SBBase

from .portfolio import (
    PortfolioQUBO,
    compute_delta_p,
    compute_sigma_matrix,
    read_portfolio_instance,
    write_portfolio_instance,
    read_portfolio_solution,
    write_portfolio_solution,
)

from .benchmark_reference import (
    TOSHIBA_SBM,
    ARXIV_2507,
    compare_results,
    print_comparison,
    plot_cut_comparison,
    plot_time_comparison,
    plot_speedup,
    plot_gap_distribution,
    plot_scaling,
)

__all__ = [
    "BSB", "DSB", "SBBase",
    "read_gset", "maxcut_value", "GSET_BEST_KNOWN",
    "gset_benchmark", "print_gset_results", "make_heterogeneous_tasks",
    "PortfolioQUBO", "compute_delta_p", "compute_sigma_matrix",
    "read_portfolio_instance", "write_portfolio_instance",
    "read_portfolio_solution", "write_portfolio_solution",
    "TOSHIBA_SBM", "ARXIV_2507",
    "compare_results", "print_comparison",
    "plot_cut_comparison", "plot_time_comparison", "plot_speedup",
    "plot_gap_distribution", "plot_scaling",
]

try:
    from ._core import (
        sb_solve, sb_solve_shared, sb_solve_sparse,
        sb_solve_heterogeneous, sb_solve_heterogeneous_dense,
        sb_microbench, sb_bench_spmv,
    )
    __all__ += [
        "sb_solve", "sb_solve_shared", "sb_solve_sparse",
        "sb_solve_heterogeneous", "sb_solve_heterogeneous_dense",
        "sb_microbench", "sb_bench_spmv",
    ]
except ImportError:
    pass
