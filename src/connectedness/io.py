"""I/O helpers for the common long → wide price format."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_long_prices(
    path: str | Path,
    *,
    time_col: str = "timestamp",
    asset_col: str = "asset",
    price_col: str = "price",
) -> pd.DataFrame:
    """Load a long-format price table from CSV or Parquet.

    The file is detected by extension. Required columns are
    ``time_col``, ``asset_col`` and ``price_col``.
    """
    p = Path(path)
    if p.suffix.lower() == ".parquet":
        df = pd.read_parquet(p)
    elif p.suffix.lower() in {".csv", ".txt"}:
        df = pd.read_csv(p)
    else:
        raise ValueError(f"Unsupported extension {p.suffix!r}; use .parquet or .csv")
    required = {time_col, asset_col, price_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df[time_col] = pd.to_datetime(df[time_col])
    return df


def pivot_to_wide(
    df: pd.DataFrame,
    *,
    time_col: str = "timestamp",
    asset_col: str = "asset",
    price_col: str = "price",
) -> pd.DataFrame:
    """Pivot a long-format price DataFrame to a wide (rows=time, cols=asset) table."""
    sorted_df = df.sort_values([asset_col, time_col])
    return sorted_df.pivot(  # noqa: PD010
        index=time_col, columns=asset_col, values=price_col
    ).sort_index()


__all__ = ["load_long_prices", "pivot_to_wide"]
