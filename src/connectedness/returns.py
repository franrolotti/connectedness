"""Return computations from intraday or daily prices."""

from __future__ import annotations

import numpy as np
import pandas as pd


def simple_returns(prices: pd.DataFrame, *, drop_inf: bool = True) -> pd.DataFrame:
    """Compute simple returns ``r_t = P_t - P_{t-1}`` per column.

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
        Returns with the original :class:`~pandas.DatetimeIndex` and an
        additional ``"date"`` column with the calendar date of each row,
        used by :func:`connectedness.realized.realized_covariance`.
    """
    if not prices.index.is_monotonic_increasing:
        prices = prices.sort_index()
    rets = prices.diff().dropna()
    if drop_inf:
        rets = rets.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    rets = rets.copy()
    rets["date"] = pd.to_datetime(rets.index).normalize()
    return rets


def log_returns(prices: pd.DataFrame, *, drop_inf: bool = True) -> pd.DataFrame:
    """Compute log returns ``r_t = log(P_t) - log(P_{t-1})`` per column.

    Behaves like :func:`simple_returns` but applies a logarithm first.
    Inputs with non-positive prices will produce NaN/inf rows that are
    dropped when ``drop_inf=True``.
    """
    if not prices.index.is_monotonic_increasing:
        prices = prices.sort_index()
    with np.errstate(divide="ignore", invalid="ignore"):
        rets = np.log(prices.to_numpy())
    rets = pd.DataFrame(rets, index=prices.index, columns=prices.columns).diff().dropna()
    if drop_inf:
        rets = rets.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    rets = rets.copy()
    rets["date"] = pd.to_datetime(rets.index).normalize()
    return rets


__all__ = ["log_returns", "simple_returns"]
