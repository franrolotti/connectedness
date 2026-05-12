"""connectedness: Diebold-Yilmaz spillover indices in Python."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from .diagnostics import needs_pit, normality_report
from .fevd import generalized_vd
from .io import load_long_prices, pivot_to_wide
from .mhar import MHARConfig, MHARFit, build_lags, fit_mhar, fit_mhar_fixed_alpha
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
from .returns import log_returns, simple_returns
from .spillover import (
    SpilloverResult,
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
    "MHARConfig",
    "MHARFit",
    "PipelineResult",
    "RealizedMeasures",
    "SpilloverPipeline",
    "SpilloverResult",
    "__version__",
    "build_lags",
    "compute_realized_measures",
    "fit_mhar",
    "fit_mhar_fixed_alpha",
    "generalized_vd",
    "load_long_prices",
    "log_returns",
    "needs_pit",
    "normality_report",
    "pit_series",
    "pit_transform",
    "pivot_to_wide",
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
