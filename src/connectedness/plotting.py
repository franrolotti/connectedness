"""Optional plotting helpers (requires ``connectedness[plots]``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeAlias

import pandas as pd

from .spillover import RollingSpilloverResult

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


RollingInput: TypeAlias = RollingSpilloverResult | pd.Series | pd.DataFrame


def _tsi_series(rolling: RollingInput) -> pd.Series:
    if isinstance(rolling, RollingSpilloverResult):
        return rolling.tsi
    if isinstance(rolling, pd.DataFrame):
        return rolling["tsi"]
    return rolling


def plot_rolling_tsi(
    rolling: RollingInput | dict[str, RollingInput],
    *,
    title: str = "Rolling Total Spillover Index",
    ylabel: str = "TSI (%)",
    ax: Axes | None = None,
) -> Axes:
    """Plot one or several rolling TSI time series on the same axis.

    ``rolling`` is a :class:`~connectedness.spillover.RollingSpilloverResult`,
    a TSI ``Series``, a ``DataFrame`` with a ``"tsi"`` column, or a dict of
    any of these keyed by legend label (e.g. ``PipelineResult.rolling``).
    """
    plt = _require_mpl()
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))
    series = rolling if isinstance(rolling, dict) else {"TSI": rolling}
    for label, item in series.items():
        _tsi_series(item).plot(ax=ax, lw=1.2, label=label)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle=":", linewidth=0.5)
    ax.legend()
    return ax


def plot_rolling_net(
    rolling: RollingSpilloverResult,
    *,
    title: str = "Rolling NET directional spillovers",
    ylabel: str = "NET (%)",
    ax: Axes | None = None,
) -> Axes:
    """Plot the rolling NET (TO - FROM) spillover of every market.

    Positive values mark net transmitters and negative values net
    receivers (Diebold and Yilmaz 2012, section 2.3).
    """
    plt = _require_mpl()
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))
    for market in rolling.net.columns:
        rolling.net[market].plot(ax=ax, lw=1.2, label=str(market))
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle=":", linewidth=0.5)
    ax.legend()
    return ax


__all__ = ["plot_rolling_net", "plot_rolling_tsi"]
