"""connectedness: Diebold-Yilmaz spillover indices in Python."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from .diagnostics import needs_pit, normality_report
from .fevd import generalized_vd, ma_coefficients
from .io import load_long_prices, pivot_to_wide
from .mhar import (
    MHARConfig,
    MHARFit,
    build_lags,
    fit_mhar,
    fit_mhar_fixed_alpha,
    mhar_var_coefficients,
)
from .pipeline import PipelineResult, SpilloverPipeline
from .realized import (
    RealizedMeasures,
    compute_realized_measures,
    realized_covariance,
    realized_semicov,
    realized_variance,
    summary_table,
    vech_frame,
)
from .returns import log_returns, pct_returns, price_differences, simple_returns
from .spillover import (
    DEFAULT_HORIZON,
    RollingSpilloverResult,
    SpilloverResult,
    fevd_from_fit,
    rolling_spillover,
    spillover_metrics,
    static_spillover,
)
from .transforms import pit_series, pit_transform

try:
    __version__ = version("connectedness")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.0.0+local"

__all__ = [
    "DEFAULT_HORIZON",
    "MHARConfig",
    "MHARFit",
    "PipelineResult",
    "RealizedMeasures",
    "RollingSpilloverResult",
    "SpilloverPipeline",
    "SpilloverResult",
    "__version__",
    "build_lags",
    "compute_realized_measures",
    "fevd_from_fit",
    "fit_mhar",
    "fit_mhar_fixed_alpha",
    "generalized_vd",
    "load_long_prices",
    "log_returns",
    "ma_coefficients",
    "mhar_var_coefficients",
    "needs_pit",
    "normality_report",
    "pct_returns",
    "pit_series",
    "pit_transform",
    "pivot_to_wide",
    "price_differences",
    "realized_covariance",
    "realized_semicov",
    "realized_variance",
    "rolling_spillover",
    "simple_returns",
    "spillover_metrics",
    "static_spillover",
    "summary_table",
    "vech_frame",
]
