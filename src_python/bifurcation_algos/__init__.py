"""
Simulated Bifurcation package for combinatorial optimization.
Includes SB solvers (BSB/DSB), Max-Cut utilities, and portfolio optimization (QUBO).
"""

from .simulated_bifurcation import (
    BSB,
    DSB,
    SBBase,
    read_gset,
    maxcut_value,
    GSET_BEST_KNOWN,
    gset_benchmark,
    print_gset_results,
)

from .portfolio import (
    PortfolioQUBO,
    compute_delta_p,
    compute_sigma_matrix,
    read_portfolio_instance,
    write_portfolio_instance,
    read_portfolio_solution,
    write_portfolio_solution,
)

_portfolio_exports = [
    "PortfolioQUBO",
    "compute_delta_p",
    "compute_sigma_matrix",
    "read_portfolio_instance",
    "write_portfolio_instance",
    "read_portfolio_solution",
    "write_portfolio_solution",
]

from .benchmark_reference import (
    TOSHIBA_SBM,
    ARXIV_2507,
    compare_results,
    print_comparison,
)

_sb_exports = [
    "BSB",
    "DSB",
    "SBBase",
    "read_gset",
    "maxcut_value",
    "GSET_BEST_KNOWN",
    "gset_benchmark",
    "print_gset_results",
    "TOSHIBA_SBM",
    "ARXIV_2507",
    "compare_results",
    "print_comparison",
]

# Import Rust core module if available
_rust_exports = []
try:
    from ._core import (
        sb_solve, sb_solve_shared, sb_solve_sparse,
        sb_microbench, sb_microbench_shared, sb_microbench_sparse,
        sb_bench_matvec, sb_bench_spmv,
    )
    _rust_exports = [
        "sb_solve", "sb_solve_shared", "sb_solve_sparse",
        "sb_microbench", "sb_microbench_shared", "sb_microbench_sparse",
        "sb_bench_matvec", "sb_bench_spmv",
    ]
except ImportError:
    # Rust module not built yet
    pass

__all__ = _sb_exports + _portfolio_exports + _rust_exports
