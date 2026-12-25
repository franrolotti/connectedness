"""Mixed-frequency HAR (MHAR) lag construction and LASSO fit."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.linear_model import MultiTaskLasso, MultiTaskLassoCV
from sklearn.model_selection import KFold, TimeSeriesSplit

SEED = 12345


@dataclass(frozen=True)
class MHARConfig:
    """Configuration for the MHAR-LASSO estimator.

    Attributes
    ----------
    daily_lag, weekly_window, monthly_window
        Lag, weekly-average window, and monthly-average window in days.
    cv_folds
        Number of CV folds for `MultiTaskLassoCV`. Ignored when ``fixed_alpha``
        is supplied.
    cv_strategy
        How the CV folds are built. ``"kfold"`` (default) uses shuffled
        ``KFold``, as in the original research code: training folds can
        contain observations that come after the validation fold, so future
        information leaks into the choice of ``alpha``. ``"timeseries"`` uses
        ``TimeSeriesSplit``, where every validation fold comes after its
        training data. See the methodology notes.
    alpha_grid
        Candidate regularization strengths.
    max_iter, tol
        Solver parameters.
    n_jobs
        Parallelism for CV.
    seed
        Random state for the KFold split (unused with ``"timeseries"``).
    fast
        If True, use a coarser CV (3 folds, 12 alphas) and looser solver
        tolerance — useful for rolling-window fits.
    """

    daily_lag: int = 1
    weekly_window: int = 7
    monthly_window: int = 30
    cv_folds: int = 5
    cv_strategy: Literal["kfold", "timeseries"] = "kfold"
    alpha_grid: tuple[float, ...] = field(
        default_factory=lambda: tuple(np.logspace(-4, 1, 60).tolist())
    )
    max_iter: int = 1_000_000
    tol: float = 1e-10
    n_jobs: int = -1
    seed: int = SEED
    fast: bool = False

    def __post_init__(self) -> None:
        if self.cv_strategy not in ("kfold", "timeseries"):
            raise ValueError(
                f"cv_strategy must be 'kfold' or 'timeseries', got {self.cv_strategy!r}"
            )

    @classmethod
    def fast_preset(cls) -> MHARConfig:
        return cls(
            cv_folds=3,
            alpha_grid=tuple(np.logspace(-3, 0, 12).tolist()),
            max_iter=200_000,
            tol=1e-6,
            n_jobs=1,
            fast=True,
        )


def build_lags(df: pd.DataFrame, config: MHARConfig | None = None) -> pd.DataFrame:
    """Build the daily / weekly-average / monthly-average MHAR design matrix.

    Returns a DataFrame containing the original columns followed by
    ``_lag1``, ``_wavg`` and ``_mavg`` blocks. Rows with insufficient
    history (i.e. missing values from rolling means) are dropped.
    """
    cfg = config or MHARConfig()
    lag = df.shift(cfg.daily_lag).add_suffix("_lag1")
    wavg = (
        df.rolling(cfg.weekly_window, min_periods=cfg.weekly_window)
        .mean()
        .shift(cfg.daily_lag)
        .add_suffix("_wavg")
    )
    mavg = (
        df.rolling(cfg.monthly_window, min_periods=cfg.monthly_window)
        .mean()
        .shift(cfg.daily_lag)
        .add_suffix("_mavg")
    )
    return pd.concat([df, lag, wavg, mavg], axis=1).dropna()


def mhar_var_coefficients(
    coef: NDArray[np.float64],
    config: MHARConfig | None = None,
) -> NDArray[np.float64]:
    r"""Map MHAR coefficient blocks to the lag matrices of the implied VAR(p).

    The MHAR model is a restricted VAR in levels. With daily lag :math:`d`,
    weekly window :math:`w` and monthly window :math:`m` (see
    :func:`build_lags`), the coefficient on :math:`y_{t-j}` is

    .. math::
        A_j = B_d\,\mathbb{1}[j = d]
            + \tfrac{1}{w} B_w\,\mathbb{1}[d \le j < d + w]
            + \tfrac{1}{m} B_m\,\mathbb{1}[d \le j < d + m],

    for :math:`j = 1, \dots, p` with :math:`p = d + \max(w, m) - 1`.

    Parameters
    ----------
    coef
        Coefficient matrix of shape ``(N, 3N)`` ordered as the daily, weekly
        and monthly blocks produced by :func:`build_lags`.
    config
        MHAR configuration holding the lag/window lengths.

    Returns
    -------
    np.ndarray
        Array of shape ``(p, N, N)``; element ``[j - 1]`` is :math:`A_j`.
    """
    cfg = config or MHARConfig()
    coef = np.asarray(coef, dtype=np.float64)
    n = coef.shape[0]
    if coef.shape != (n, 3 * n):
        raise ValueError(f"coef must have shape (N, 3N), got {coef.shape}")
    bd, bw, bm = np.split(coef, 3, axis=1)
    d, w, m = cfg.daily_lag, cfg.weekly_window, cfg.monthly_window
    p = d + max(w, m) - 1
    var_coefs = np.zeros((p, n, n), dtype=np.float64)
    var_coefs[d - 1] += bd
    var_coefs[d - 1 : d - 1 + w] += bw / w
    var_coefs[d - 1 : d - 1 + m] += bm / m
    return var_coefs


@dataclass(frozen=True)
class MHARFit:
    """Result of a single MHAR-LASSO fit.

    Attributes
    ----------
    phi1
        Coefficient on the first lag of the implied VAR, ``var_coefs[0]``
        (equal to ``B_d + B_w / w + B_m / m`` with the default ``daily_lag=1``).
    var_coefs
        Lag matrices ``A_1, ..., A_p`` of the implied VAR(p), shape
        ``(p, N, N)``; see :func:`mhar_var_coefficients`.
    coef, intercept
        Raw LASSO coefficients ``(N, 3N)`` and intercepts ``(N,)``.
    sigma
        Residual covariance ``U'U / T``.
    alpha
        LASSO penalty used.
    """

    phi1: NDArray[np.float64]
    var_coefs: NDArray[np.float64]
    coef: NDArray[np.float64]
    intercept: NDArray[np.float64]
    sigma: NDArray[np.float64]
    alpha: float


def _make_fit(
    X: NDArray[np.float64],
    Y: NDArray[np.float64],
    coef: NDArray[np.float64],
    intercept: NDArray[np.float64],
    alpha: float,
    cfg: MHARConfig,
) -> MHARFit:
    var_coefs = mhar_var_coefficients(coef, cfg)
    # numpy < 2.3.5 linked against Apple Accelerate raises spurious
    # floating-point flags in matmul ("divide by zero encountered in matmul")
    # on finite inputs with correct results. Silence the flags and check the
    # outputs instead, so a genuine overflow still fails loudly.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        residuals = Y - (X @ coef.T + intercept)
        sigma = residuals.T @ residuals / residuals.shape[0]
    if not (np.isfinite(residuals).all() and np.isfinite(sigma).all()):
        raise FloatingPointError(
            "MHAR residuals or their covariance are not finite; check the scale of the inputs"
        )
    return MHARFit(
        phi1=var_coefs[0],
        var_coefs=var_coefs,
        coef=coef,
        intercept=intercept,
        sigma=sigma,
        alpha=alpha,
    )


def fit_mhar(
    X: NDArray[np.float64],
    Y: NDArray[np.float64],
    config: MHARConfig | None = None,
) -> MHARFit:
    """Fit MultiTaskLassoCV to the MHAR design and return the implied VAR.

    The daily / weekly / monthly coefficient blocks are mapped to the lag
    matrices of the restricted VAR(p) via :func:`mhar_var_coefficients`.
    The CV folds follow ``config.cv_strategy``.
    """
    cfg = config or MHARConfig()
    cv: KFold | TimeSeriesSplit
    if cfg.cv_strategy == "timeseries":
        cv = TimeSeriesSplit(n_splits=cfg.cv_folds)
    else:
        cv = KFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.seed)
    model = MultiTaskLassoCV(
        cv=cv,
        alphas=list(cfg.alpha_grid),
        max_iter=cfg.max_iter,
        tol=cfg.tol,
        random_state=cfg.seed,
        n_jobs=cfg.n_jobs,
    ).fit(X, Y)
    return _make_fit(X, Y, model.coef_, model.intercept_, float(model.alpha_), cfg)


def fit_mhar_fixed_alpha(
    X: NDArray[np.float64],
    Y: NDArray[np.float64],
    alpha: float,
    config: MHARConfig | None = None,
) -> MHARFit:
    """Fit MultiTaskLasso with a pre-selected ``alpha``.

    Used by rolling-window estimation, where ``alpha`` is selected once
    on the full sample to keep windows comparable.
    """
    cfg = config or MHARConfig()
    model = MultiTaskLasso(
        alpha=alpha,
        max_iter=cfg.max_iter,
        tol=cfg.tol,
    ).fit(X, Y)
    return _make_fit(X, Y, model.coef_, model.intercept_, alpha, cfg)


__all__ = [
    "SEED",
    "MHARConfig",
    "MHARFit",
    "build_lags",
    "fit_mhar",
    "fit_mhar_fixed_alpha",
    "mhar_var_coefficients",
]
