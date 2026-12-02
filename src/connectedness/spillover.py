"""Diebold-Yilmaz spillover indices (static and rolling)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .fevd import generalized_vd, ma_coefficients
from .mhar import MHARConfig, MHARFit, build_lags, fit_mhar, fit_mhar_fixed_alpha

DEFAULT_HORIZON = 10


@dataclass(frozen=True)
class SpilloverResult:
    """Output of a static spillover calculation.

    Attributes
    ----------
    theta
        Raw (unnormalized) KPS generalized FEVD, shape ``(N, N)``.
    theta_normalized
        Row-normalized FEVD; rows sum to 1.
    tsi, directional_to, directional_from, net, table
        Diebold-Yilmaz indices (percentages) and the connectedness table.
    horizon
        Forecast horizon ``H`` used in the decomposition.
    """

    theta: NDArray[np.float64]
    theta_normalized: NDArray[np.float64]
    tsi: float
    directional_to: pd.Series
    directional_from: pd.Series
    net: pd.Series
    table: pd.DataFrame
    horizon: int


def check_horizon(horizon: int) -> None:
    """Raise ``ValueError`` unless ``horizon`` is a positive integer."""
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError(f"horizon must be a positive integer, got {horizon!r}")


def fevd_from_fit(
    fit: MHARFit,
    horizon: int = DEFAULT_HORIZON,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Generalized FEVD of an MHAR fit at forecast horizon ``horizon``.

    The MA coefficients are obtained from the full lag structure of the
    implied VAR(p) (``fit.var_coefs``), not only from its first lag.
    """
    check_horizon(horizon)
    return generalized_vd(ma_coefficients(fit.var_coefs, horizon), fit.sigma)


def spillover_metrics(
    theta_normalized: NDArray[np.float64],
    names: list[str] | None = None,
) -> tuple[float, pd.Series, pd.Series, pd.Series]:
    """Compute TSI, directional TO/FROM, and NET spillovers from a normalized FEVD.

    Returns the total spillover index as a percentage in ``[0, 100]``.
    """
    n = theta_normalized.shape[0]
    spill_mat = theta_normalized * 100.0
    tsi = float((spill_mat.sum() - np.trace(spill_mat)) / n)
    to_ = spill_mat.sum(axis=0) - np.diag(spill_mat)
    from_ = spill_mat.sum(axis=1) - np.diag(spill_mat)
    net_ = to_ - from_

    index = pd.Index(names) if names is not None else pd.RangeIndex(n)
    return (
        tsi,
        pd.Series(to_, index=index, name="directional_to"),
        pd.Series(from_, index=index, name="directional_from"),
        pd.Series(net_, index=index, name="net"),
    )


def _spillover_table(
    theta_normalized: NDArray[np.float64],
    names: list[str],
    to_: pd.Series,
    from_: pd.Series,
    net_: pd.Series,
) -> pd.DataFrame:
    spill_mat = theta_normalized * 100.0
    tbl = pd.DataFrame(spill_mat, index=names, columns=names)
    tbl["Directional FROM others"] = from_.to_numpy()
    tbl.loc["Directional TO others"] = [*to_.to_numpy(), float(to_.sum())]
    tbl.loc["NET Directional"] = [*net_.to_numpy(), np.nan]
    return tbl


def static_spillover(
    df: pd.DataFrame,
    config: MHARConfig | None = None,
    *,
    horizon: int = DEFAULT_HORIZON,
) -> SpilloverResult:
    """Compute the full-sample Diebold-Yilmaz spillover index.

    Parameters
    ----------
    df
        DataFrame of (typically PIT-transformed) series, one column per
        market or asset. The index must be sortable in time.
    config
        MHAR configuration; defaults to :func:`MHARConfig()`.
    horizon
        Forecast horizon ``H`` of the generalized FEVD (Diebold and Yilmaz
        2012 use ``H = 10``). ``horizon=2`` reproduces ``connectedness<0.2``.
    """
    check_horizon(horizon)
    cfg = config or MHARConfig()
    names = list(df.columns)
    xy = build_lags(df, cfg)
    x = xy.drop(columns=df.columns).to_numpy(dtype=np.float64)
    y = xy[df.columns].to_numpy(dtype=np.float64)

    fit = fit_mhar(x, y, cfg)
    theta, theta_tilde = fevd_from_fit(fit, horizon)
    tsi, to_, from_, net_ = spillover_metrics(theta_tilde, names)
    tbl = _spillover_table(theta_tilde, names, to_, from_, net_)
    return SpilloverResult(
        theta=theta,
        theta_normalized=theta_tilde,
        tsi=tsi,
        directional_to=to_,
        directional_from=from_,
        net=net_,
        table=tbl,
        horizon=horizon,
    )


def rolling_spillover(
    df: pd.DataFrame,
    window: int = 365,
    config: MHARConfig | None = None,
    *,
    alpha: float | None = None,
    horizon: int = DEFAULT_HORIZON,
    n_jobs: int = 1,
    progress: bool = False,
) -> pd.DataFrame:
    """Compute a rolling-window Diebold-Yilmaz TSI.

    The penalty ``alpha`` is fixed across windows. If not provided, it is
    selected once on the full sample via CV (``fit_mhar``). ``horizon`` is
    the forecast horizon of the generalized FEVD (see :func:`static_spillover`).

    Returns
    -------
    DataFrame
        Single-column DataFrame ``"tsi"`` indexed by the last date of each window.
    """
    check_horizon(horizon)
    cfg = config or MHARConfig.fast_preset()

    if alpha is None:
        xy_full = build_lags(df, cfg)
        x_full = xy_full.drop(columns=df.columns).to_numpy(dtype=np.float64)
        y_full = xy_full[df.columns].to_numpy(dtype=np.float64)
        alpha = fit_mhar(x_full, y_full, cfg).alpha

    starts = range(len(df) - window + 1)

    def one_window(start: int) -> tuple[pd.Timestamp, float] | None:
        wdf = df.iloc[start : start + window]
        xy = build_lags(wdf, cfg)
        if xy.empty:
            return None
        xw = xy.drop(columns=df.columns).to_numpy(dtype=np.float64)
        yw = xy[df.columns].to_numpy(dtype=np.float64)
        fit = fit_mhar_fixed_alpha(xw, yw, alpha, cfg)
        _, theta_tilde = fevd_from_fit(fit, horizon)
        tsi, *_ = spillover_metrics(theta_tilde)
        return xy.index[-1], tsi

    iterator = starts
    if progress:
        try:
            from tqdm import tqdm

            iterator = tqdm(starts, desc="rolling TSI")
        except ImportError:  # pragma: no cover
            pass

    if n_jobs == 1:
        results = [one_window(s) for s in iterator]
    else:
        try:
            from joblib import Parallel, delayed
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "joblib is required for n_jobs != 1; "
                "install with `pip install connectedness[parallel]`"
            ) from exc
        results = Parallel(n_jobs=n_jobs)(delayed(one_window)(s) for s in iterator)

    results = [r for r in results if r is not None]
    dates, vals = zip(*results, strict=True)
    return pd.DataFrame({"tsi": vals}, index=pd.DatetimeIndex(dates, name="date"))


__all__ = [
    "DEFAULT_HORIZON",
    "SpilloverResult",
    "fevd_from_fit",
    "rolling_spillover",
    "spillover_metrics",
    "static_spillover",
]
