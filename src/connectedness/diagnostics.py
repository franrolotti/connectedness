"""Normality diagnostics and PIT decision helper."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import anderson, jarque_bera, kurtosis, normaltest, shapiro, skew


def normality_report(
    df: pd.DataFrame,
    *,
    alpha: float = 0.05,
    decision: str = "jarque_bera",
) -> pd.DataFrame:
    """Per-series normality diagnostics.

    Returns one row per column with:

    - ``mean``, ``std``, ``skew``, ``ex_kurtosis``
    - Jarque-Bera statistic + p-value
    - Shapiro-Wilk statistic + p-value (skipped for n > 5000)
    - D'Agostino K² statistic + p-value
    - Anderson-Darling statistic (no p-value; critical values are dist-specific)
    - ``should_pit`` flag: True when the selected ``decision`` test rejects
      normality at level ``alpha``.

    Parameters
    ----------
    decision
        Which p-value to use for ``should_pit``. One of
        ``"jarque_bera"``, ``"shapiro"``, ``"dagostino"``.
    """
    valid = {"jarque_bera", "shapiro", "dagostino"}
    if decision not in valid:
        raise ValueError(f"decision must be one of {valid}, got {decision!r}")

    rows: list[dict[str, float | bool]] = []
    for col in df.columns:
        x = df[col].dropna().to_numpy(dtype=np.float64)
        if x.size < 8:
            rows.append({"column": col, "n": x.size, "should_pit": False})
            continue

        jb_stat, jb_p = jarque_bera(x)
        kk_stat, kk_p = normaltest(x)
        if x.size <= 5000:
            sw_stat, sw_p = shapiro(x)
        else:
            sw_stat, sw_p = np.nan, np.nan
        with warnings.catch_warnings():
            # SciPy >=1.17 emits a FutureWarning when `method` is omitted; the
            # default ('interpolate') matches our intent and is stable across
            # versions, so we silence the warning rather than pin a floor that
            # would constrain Python 3.10 support.
            warnings.simplefilter("ignore", FutureWarning)
            ad = anderson(x, dist="norm")

        p_for_decision = {
            "jarque_bera": jb_p,
            "shapiro": sw_p,
            "dagostino": kk_p,
        }[decision]
        should = bool(np.isfinite(p_for_decision) and p_for_decision < alpha)

        rows.append(
            {
                "column": col,
                "n": x.size,
                "mean": float(x.mean()),
                "std": float(x.std(ddof=1)),
                "skew": float(skew(x)),
                "ex_kurtosis": float(kurtosis(x, fisher=True)),
                "jb_stat": float(jb_stat),
                "jb_p": float(jb_p),
                "sw_stat": float(sw_stat),
                "sw_p": float(sw_p),
                "dagostino_stat": float(kk_stat),
                "dagostino_p": float(kk_p),
                "ad_stat": float(ad.statistic),
                "should_pit": should,
            }
        )

    return pd.DataFrame(rows).set_index("column")


def needs_pit(
    series: pd.Series,
    *,
    alpha: float = 0.05,
    test: str = "jarque_bera",
) -> bool:
    """Return True if normality of ``series`` is rejected at level ``alpha``."""
    report = normality_report(series.to_frame(), alpha=alpha, decision=test)
    return bool(report.iloc[0]["should_pit"])


__all__ = ["needs_pit", "normality_report"]
