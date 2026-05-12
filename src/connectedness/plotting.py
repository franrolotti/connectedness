"""Optional plotting helpers (requires ``connectedness[plots]``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from matplotlib.axes import Axes


def _require_mpl() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "matplotlib is required; install with `pip install connectedness[plots]`"
        ) from exc
    return plt


def plot_rolling_tsi(
    rolling: pd.DataFrame | dict[str, pd.DataFrame],
    *,
    title: str = "Rolling Total Spillover Index",
    ylabel: str = "TSI (%)",
    ax: Axes | None = None,
) -> Axes:
    """Plot one or several rolling TSI time series on the same axis."""
    plt = _require_mpl()
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))
    series = rolling if isinstance(rolling, dict) else {"TSI": rolling}
    for label, df in series.items():
        df["tsi"].plot(ax=ax, lw=1.2, label=label)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle=":", linewidth=0.5)
    ax.legend()
    return ax


__all__ = ["plot_rolling_tsi"]
