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
    example_gset,
    example_gset2,
    example_random_10,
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

_sb_exports = [
    "BSB",
    "DSB",
    "SBBase",
    "read_gset",
    "maxcut_value",
    "example_gset",
    "example_gset2",
    "example_random_10",
]

# Import Rust core module if available
try:
    from . import _core
    __all__ = _sb_exports + _portfolio_exports + ["_core"]
except ImportError:
    # Rust module not built yet
    __all__ = _sb_exports + _portfolio_exports
