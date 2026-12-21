"""Diebold-Yilmaz spillover indices (static and rolling)."""

from __future__ import annotations

from collections.abc import Iterable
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
    alpha
        LASSO penalty selected by cross-validation.
    """

    theta: NDArray[np.float64]
    theta_normalized: NDArray[np.float64]
    tsi: float
    directional_to: pd.Series
    directional_from: pd.Series
    net: pd.Series
    table: pd.DataFrame
    horizon: int
    alpha: float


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
        alpha=fit.alpha,
    )


@dataclass(frozen=True)
class RollingSpilloverResult:
    """Output of a rolling-window spillover calculation.

    Every time-indexed attribute is indexed by the date of the last
    observation in each estimation window.

    Attributes
    ----------
    tsi
        Total spillover index (%) per window.
    directional_to, directional_from, net
        Directional TO others, FROM others and NET (TO - FROM) spillovers
        (%), one column per market.
    pairwise
        Normalized FEVD entries ``100 * theta_tilde[i, j]`` (%), the share
        of the forecast-error variance of market ``i`` due to shocks in
        market ``j``. Columns are a ``MultiIndex`` with levels
        ``("to", "from")``, so ``pairwise[("A", "B")]`` is the spillover
        from ``B`` to ``A``. Diagonal entries ``(i, i)`` are own shares.
    alpha
        LASSO penalty used in every window (selected on the full sample
        unless passed explicitly).
    horizon
        Forecast horizon ``H`` of the generalized FEVD.
    window
        Number of observations in each regression.
    """

    tsi: pd.Series
    directional_to: pd.DataFrame
    directional_from: pd.DataFrame
    net: pd.DataFrame
    pairwise: pd.DataFrame
    alpha: float
    horizon: int
    window: int


def rolling_spillover(
    df: pd.DataFrame,
    window: int = 365,
    config: MHARConfig | None = None,
    *,
    alpha: float | None = None,
    horizon: int = DEFAULT_HORIZON,
    n_jobs: int = 1,
    progress: bool = False,
) -> RollingSpilloverResult:
    """Compute rolling-window Diebold-Yilmaz spillover indices.

    The MHAR design matrix is built once on the full sample and each window
    takes ``window`` consecutive rows of it, so every regression is
    estimated on exactly ``window`` observations and the lagged regressors
    of a window's first rows use the data that precede the window. The
    first ``daily_lag + max(weekly_window, monthly_window) - 1`` rows of
    ``df`` (30 with the defaults) only supply lags, so the first window
    ends at row ``30 + window - 1`` of ``df``.

    The penalty ``alpha`` is fixed across windows. If not provided, it is
    selected once on the full sample with :func:`fit_mhar`, using the same
    ``config`` and design matrix as :func:`static_spillover`; with the same
    ``config`` both functions therefore use the same ``alpha``.

    Parameters
    ----------
    df
        DataFrame of (typically PIT-transformed) series, one column per
        market or asset.
    window
        Number of observations in each rolling regression. Must exceed the
        number of parameters per MHAR equation (``3 * n_markets + 1`` with
        the default lags), i.e. be at least ``3 * n_markets + 2``.
    config
        MHAR configuration used both for selecting ``alpha`` and for the
        per-window fits; defaults to :func:`MHARConfig()`, as in
        :func:`static_spillover`. :meth:`MHARConfig.fast_preset` trades
        precision for speed.
    alpha
        Fixed LASSO penalty. Skips the full-sample cross-validation.
    horizon
        Forecast horizon ``H`` of the generalized FEVD (see
        :func:`static_spillover`).
    n_jobs
        Number of joblib workers across windows (requires
        ``connectedness[parallel]`` when ``!= 1``).
    progress
        Show a tqdm progress bar if tqdm is installed.

    Returns
    -------
    RollingSpilloverResult
        TSI, directional, NET and pairwise spillovers per window, plus the
        ``alpha``, ``horizon`` and ``window`` used.
    """
    check_horizon(horizon)
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 1:
        raise ValueError(f"window must be a positive integer, got {window!r}")
    window = int(window)
    cfg = config or MHARConfig()
    names = list(df.columns)

    xy = build_lags(df, cfg)
    if len(xy) < window:
        raise ValueError(
            f"window={window} exceeds the {len(xy)} observations available after "
            "building the MHAR lags"
        )
    x = xy.drop(columns=df.columns).to_numpy(dtype=np.float64)
    y = xy[df.columns].to_numpy(dtype=np.float64)
    # Each equation has x.shape[1] slopes plus an intercept; with no more rows
    # than parameters the fit is exact and the residual covariance degenerates.
    min_window = x.shape[1] + 2
    if window < min_window:
        raise ValueError(
            f"window={window} is too small: each regression has {x.shape[1] + 1} "
            f"parameters per equation, so window must be at least {min_window}"
        )

    if alpha is None:
        alpha = fit_mhar(x, y, cfg).alpha
    alpha_ = float(alpha)

    starts = range(len(xy) - window + 1)

    def one_window(start: int) -> NDArray[np.float64]:
        stop = start + window
        fit = fit_mhar_fixed_alpha(x[start:stop], y[start:stop], alpha_, cfg)
        _, theta_tilde = fevd_from_fit(fit, horizon)
        return theta_tilde

    iterator: Iterable[int] = starts
    if progress:
        try:
            from tqdm import tqdm

            iterator = tqdm(starts, desc="rolling spillover")
        except ImportError:  # pragma: no cover
            pass

    if n_jobs == 1:
        thetas = [one_window(s) for s in iterator]
    else:
        try:
            from joblib import Parallel, delayed
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "joblib is required for n_jobs != 1; "
                "install with `pip install connectedness[parallel]`"
            ) from exc
        thetas = Parallel(n_jobs=n_jobs)(delayed(one_window)(s) for s in iterator)

    dates = pd.DatetimeIndex(xy.index[window - 1 :], name="date")
    stack = np.stack(thetas)
    tsi = np.empty(len(stack))
    to_ = np.empty((len(stack), len(names)))
    from_ = np.empty_like(to_)
    net_ = np.empty_like(to_)
    for t, theta_tilde in enumerate(stack):
        tsi[t], to_t, from_t, net_t = spillover_metrics(theta_tilde)
        to_[t], from_[t], net_[t] = to_t.to_numpy(), from_t.to_numpy(), net_t.to_numpy()

    markets = pd.Index(names, name="market")
    pair_cols = pd.MultiIndex.from_product([names, names], names=["to", "from"])
    return RollingSpilloverResult(
        tsi=pd.Series(tsi, index=dates, name="tsi"),
        directional_to=pd.DataFrame(to_, index=dates, columns=markets),
        directional_from=pd.DataFrame(from_, index=dates, columns=markets),
        net=pd.DataFrame(net_, index=dates, columns=markets),
        pairwise=pd.DataFrame(
            100.0 * stack.reshape(len(stack), -1), index=dates, columns=pair_cols
        ),
        alpha=alpha_,
        horizon=horizon,
        window=window,
    )


__all__ = [
    "DEFAULT_HORIZON",
    "RollingSpilloverResult",
    "SpilloverResult",
    "fevd_from_fit",
    "rolling_spillover",
    "spillover_metrics",
    "static_spillover",
]
