"""Intraday price changes: differences, log returns and percentage returns.

All transforms share the same conventions:

- Rows are sorted by timestamp before differencing.
- The first row (which has no predecessor) is dropped.
- With ``drop_inf=True``, rows containing ``±inf`` or NaN in any column are
  dropped.
- A ``"date"`` column with the calendar date of each row is appended; it is
  what :func:`connectedness.realized.realized_covariance` groups on.

**Overnight boundary.** Changes are computed on the whole series, not
within each day. The first change of day *d* therefore spans the last
observation of day *d-1* and the first observation of day *d*, and it is
assigned to day *d* (the date of its end point).
"""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
import pandas as pd

ReturnTransform = Literal["diff", "log", "pct"]
"""Name of a price-change transform: ``"diff"``, ``"log"`` or ``"pct"``."""


def _sorted(prices: pd.DataFrame) -> pd.DataFrame:
    if not prices.index.is_monotonic_increasing:
        return prices.sort_index()
    return prices


def _finalize(changes: pd.DataFrame, *, drop_inf: bool) -> pd.DataFrame:
    changes = changes.dropna()
    if drop_inf:
        changes = changes.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    changes = changes.copy()
    changes["date"] = pd.to_datetime(changes.index).normalize()
    return changes


def price_differences(prices: pd.DataFrame, *, drop_inf: bool = True) -> pd.DataFrame:
    """Compute price differences ``Δp_t = P_t - P_{t-1}`` per column.

    This is the default transform of
    :class:`~connectedness.pipeline.SpilloverPipeline`. Unlike ratio or log
    returns it is well defined when prices are zero or negative, as is
    common in wholesale electricity markets.

    Parameters
    ----------
    prices
        Wide DataFrame indexed by a sortable timestamp, columns are
        markets / assets.
    drop_inf
        If True, replace ``±inf`` with NaN and drop rows with any NaN.

    Returns
    -------
    DataFrame
        Price differences with the original :class:`~pandas.DatetimeIndex`
        and an additional ``"date"`` column with the calendar date of each
        row. See the module docstring for the overnight-boundary convention.
    """
    return _finalize(_sorted(prices).diff(), drop_inf=drop_inf)


def _require_positive(prices: pd.DataFrame, transform: str) -> None:
    """Raise ``ValueError`` if any non-missing price is zero or negative.

    Ratio-based transforms are undefined (``log``) or have a meaningless sign
    (``pct``) for non-positive prices, and silently dropping those rows would
    remove whole timestamps, or whole days, from every column.
    """
    values = prices.to_numpy(dtype=float)
    bad = values <= 0  # NaN compares False, so missing values pass through
    if bad.any():
        n_bad = int(bad.sum())
        cols = [str(c) for c in prices.columns[bad.any(axis=0)]]
        first = prices.index[bad.any(axis=1)].min()
        raise ValueError(
            f"{transform} requires strictly positive prices, but found {n_bad} "
            f"non-positive value(s) in column(s) {cols} (first at {first}). "
            "Use `price_differences` (returns='diff') for prices that can be "
            "zero or negative."
        )


def log_returns(prices: pd.DataFrame, *, drop_inf: bool = True) -> pd.DataFrame:
    """Compute log returns ``r_t = log(P_t) - log(P_{t-1})`` per column.

    Behaves like :func:`price_differences` but applies a logarithm first.
    Prices must be strictly positive; use :func:`price_differences` for
    prices that can be zero or negative.

    Raises
    ------
    ValueError
        If any non-missing price is zero or negative.
    """
    _require_positive(prices, "log_returns")
    changes = np.log(_sorted(prices)).diff()
    return _finalize(changes, drop_inf=drop_inf)


def pct_returns(prices: pd.DataFrame, *, drop_inf: bool = True) -> pd.DataFrame:
    """Compute percentage (simple) returns ``r_t = P_t / P_{t-1} - 1`` per column.

    Behaves like :func:`price_differences`. Prices must be strictly
    positive: after a negative price the sign of the return is inverted
    (``-10 -> 5`` gives ``-1.5``), and a zero price divides by zero. Use
    :func:`price_differences` for prices that can be zero or negative.

    Raises
    ------
    ValueError
        If any non-missing price is zero or negative.
    """
    _require_positive(prices, "pct_returns")
    prices = _sorted(prices)
    changes = prices / prices.shift(1) - 1.0
    return _finalize(changes, drop_inf=drop_inf)


_TRANSFORMS = {
    "diff": price_differences,
    "log": log_returns,
    "pct": pct_returns,
}


def _price_changes(
    prices: pd.DataFrame,
    transform: ReturnTransform = "diff",
    *,
    drop_inf: bool = True,
) -> pd.DataFrame:
    """Dispatch to :func:`price_differences`, :func:`log_returns` or :func:`pct_returns`.

    Parameters
    ----------
    prices
        Wide DataFrame indexed by a sortable timestamp.
    transform
        ``"diff"`` (default), ``"log"`` or ``"pct"``.
    drop_inf
        Forwarded to the selected transform.
    """
    _check_transform(transform)
    return _TRANSFORMS[transform](prices, drop_inf=drop_inf)


def _check_transform(transform: object) -> None:
    """Raise ``ValueError`` if ``transform`` is not a known transform name."""
    if not isinstance(transform, str) or transform not in _TRANSFORMS:
        raise ValueError(
            f"Unknown returns transform {transform!r}; expected one of {tuple(_TRANSFORMS)}."
        )


def simple_returns(prices: pd.DataFrame, *, drop_inf: bool = True) -> pd.DataFrame:
    """Deprecated alias of :func:`price_differences`.

    .. deprecated:: 0.3.0
        Despite its name this function computes price *differences*
        ``P_t - P_{t-1}``, not simple returns. Use
        :func:`price_differences` for the same behaviour or
        :func:`pct_returns` for ``P_t / P_{t-1} - 1``. It will be removed
        in 1.0.0.
    """
    warnings.warn(
        "`simple_returns` is deprecated and will be removed in connectedness 1.0.0: "
        "it computes price differences P_t - P_{t-1}, not simple returns. "
        "Use `price_differences` (same behaviour) or `pct_returns` (P_t / P_{t-1} - 1).",
        FutureWarning,
        stacklevel=2,
    )
    return price_differences(prices, drop_inf=drop_inf)


__all__ = [
    "ReturnTransform",
    "log_returns",
    "pct_returns",
    "price_differences",
    "simple_returns",
]
