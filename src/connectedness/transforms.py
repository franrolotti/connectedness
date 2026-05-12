"""Probability-integral transform (PIT) to standard normal."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata


def pit_series(x: pd.Series, *, clip: float = 1e-6) -> pd.Series:
    """Empirical-CDF PIT followed by inverse standard normal.

    Computes ``Phi^{-1}(F_n(x))`` where ``F_n`` is the empirical CDF with
    average ranks. Ties are broken by averaging ranks. The empirical
    quantiles are clipped to ``[clip, 1 - clip]`` before the inverse
    normal to avoid ``±inf``.

    NaN values are preserved at their original index positions.
    """
    s = x.dropna()
    if s.empty:
        return pd.Series(index=x.index, dtype=float, name=x.name)
    ranks = rankdata(s.to_numpy(), method="average")
    u = np.clip(ranks / (len(s) + 1), clip, 1.0 - clip)
    z = norm.ppf(u)
    out = pd.Series(z, index=s.index, name=x.name)
    return out.reindex(x.index)


def pit_transform(df: pd.DataFrame, *, clip: float = 1e-6) -> pd.DataFrame:
    """Apply :func:`pit_series` column-wise.

    Each column is transformed independently using its own empirical CDF.
    The output preserves the input index, with NaN where the input was NaN.
    """
    return pd.DataFrame(
        {col: pit_series(df[col], clip=clip) for col in df.columns},
        index=df.index,
    )


__all__ = ["pit_series", "pit_transform"]
