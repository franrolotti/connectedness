"""Realized (semi)covariance measures and vech utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


def _stack_daily(
    rets: pd.DataFrame,
) -> tuple[pd.DatetimeIndex, list[str], dict[pd.Timestamp, np.ndarray]]:
    if "date" not in rets.columns:
        raise ValueError(
            "`rets` must contain a 'date' column; see `connectedness.returns.simple_returns`."
        )
    value_cols = [c for c in rets.columns if c != "date"]
    blocks: dict[pd.Timestamp, np.ndarray] = {}
    for day, grp in rets.groupby("date", sort=True):
        ts = pd.Timestamp(day)  # type: ignore[arg-type]
        blocks[ts] = grp[value_cols].to_numpy(dtype=np.float64)
    dates = pd.DatetimeIndex(sorted(blocks))
    return dates, value_cols, blocks


def realized_covariance(rets: pd.DataFrame) -> dict[pd.Timestamp, pd.DataFrame]:
    r"""Daily realized covariance matrices :math:`R_d = \sum_t r_{d,t} r_{d,t}^\top`.

    Parameters
    ----------
    rets
        Intraday returns DataFrame with a ``"date"`` column (see
        :func:`connectedness.returns.simple_returns`).

    Returns
    -------
    dict[Timestamp, DataFrame]
        One ``(N, N)`` covariance matrix per day, with markets as both
        rows and columns.
    """
    dates, cols, blocks = _stack_daily(rets)
    out: dict[pd.Timestamp, pd.DataFrame] = {}
    for day in dates:
        r = blocks[day]
        mat = np.einsum("ti,tj->ij", r, r)
        out[day] = pd.DataFrame(mat, index=cols, columns=cols)
    return out


def realized_semicov(
    rets: pd.DataFrame,
) -> tuple[dict[pd.Timestamp, pd.DataFrame], dict[pd.Timestamp, pd.DataFrame]]:
    r"""Daily positive and negative realized semicovariance matrices.

    For each day :math:`d`, let :math:`r^+ = \max(r, 0)` and :math:`r^- = \min(r, 0)`. Then

    .. math::
        \mathrm{ReCov}^+_d = \sum_t \bigl(r^+_t r^{+\top}_t + r^+_t r^{-\top}_t\bigr),
        \quad
        \mathrm{ReCov}^-_d = \sum_t \bigl(r^-_t r^{-\top}_t + r^-_t r^{+\top}_t\bigr).

    With this decomposition, :math:`\mathrm{ReCov} = \mathrm{ReCov}^+ + \mathrm{ReCov}^-`.
    """
    dates, cols, blocks = _stack_daily(rets)
    pos: dict[pd.Timestamp, pd.DataFrame] = {}
    neg: dict[pd.Timestamp, pd.DataFrame] = {}
    for day in dates:
        r = blocks[day]
        rp = np.clip(r, 0.0, None)
        rn = np.clip(r, None, 0.0)
        cov_p = np.einsum("ti,tj->ij", rp, rp)
        cov_n = np.einsum("ti,tj->ij", rn, rn)
        m_plus = np.einsum("ti,tj->ij", rp, rn)
        m_minus = np.einsum("ti,tj->ij", rn, rp)
        pos[day] = pd.DataFrame(cov_p + m_plus, index=cols, columns=cols)
        neg[day] = pd.DataFrame(cov_n + m_minus, index=cols, columns=cols)
    return pos, neg


def realized_variance(rets: pd.DataFrame) -> pd.DataFrame:
    """Daily realized variances (diagonal of :func:`realized_covariance`)."""
    cov = realized_covariance(rets)
    dates = list(cov.keys())
    cols = list(next(iter(cov.values())).columns)
    rows = [np.diag(cov[d].loc[cols, cols].to_numpy()) for d in dates]
    return pd.DataFrame(rows, index=pd.DatetimeIndex(dates, name="date"), columns=cols)


def vech_frame(cov_dict: dict[pd.Timestamp, pd.DataFrame]) -> pd.DataFrame:
    """Flatten a dict of daily ``(N, N)`` covariance matrices into a vech time series.

    Column ordering: for ``markets = sorted(cols)``, emit each
    ``Var(m_i)`` followed by ``Cov(m_i, m_j)`` for ``j < i``.
    """
    if not cov_dict:
        return pd.DataFrame()
    example = next(iter(cov_dict.values()))
    markets = sorted(example.columns)

    labels: list[str] = []
    for i, mi in enumerate(markets):
        labels.append(mi)
        for j in range(i):
            labels.append(f"{mi}-{markets[j]}")

    rows: list[list[float]] = []
    dates: list[pd.Timestamp] = []
    for date in sorted(cov_dict):
        mat = cov_dict[date].loc[markets, markets].to_numpy()
        vec: list[float] = []
        for i in range(len(markets)):
            vec.append(float(mat[i, i]))
            for j in range(i):
                vec.append(float(mat[i, j]))
        rows.append(vec)
        dates.append(pd.Timestamp(date))

    return pd.DataFrame(rows, index=pd.DatetimeIndex(dates, name="date"), columns=labels)


@dataclass(frozen=True)
class RealizedMeasures:
    """Bundle of daily realized measures.

    Attributes
    ----------
    revar
        Daily realized variances (diagonal), shape ``(T, N)``.
    recov
        Vech of daily realized covariance, shape ``(T, N(N+1)/2)``.
    recov_pos, recov_neg
        Vech of positive / negative realized semicovariances.
    """

    revar: pd.DataFrame
    recov: pd.DataFrame
    recov_pos: pd.DataFrame
    recov_neg: pd.DataFrame


def compute_realized_measures(rets: pd.DataFrame) -> RealizedMeasures:
    """One-shot computation of ReVar, ReCov, ReCov⁺ and ReCov⁻ as vech time series."""
    cov = realized_covariance(rets)
    pos, neg = realized_semicov(rets)
    recov_df = vech_frame(cov)
    pos_df = vech_frame(pos)
    neg_df = vech_frame(neg)
    var_cols = [c for c in recov_df.columns if "-" not in c]
    revar_df = recov_df[sorted(var_cols)].copy()
    return RealizedMeasures(
        revar=revar_df,
        recov=recov_df,
        recov_pos=pos_df,
        recov_neg=neg_df,
    )


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column summary: mean, SD, min, Q1, median, Q3, max."""
    desc = df.describe(percentiles=[0.25, 0.5, 0.75]).T
    return desc.rename(
        columns={
            "mean": "Mean",
            "std": "SD",
            "min": "Min",
            "25%": "Q1",
            "50%": "Median",
            "75%": "Q3",
            "max": "Max",
        }
    )[["Mean", "SD", "Min", "Q1", "Median", "Q3", "Max"]]


__all__ = [
    "RealizedMeasures",
    "compute_realized_measures",
    "realized_covariance",
    "realized_semicov",
    "realized_variance",
    "summary_table",
    "vech_frame",
]
