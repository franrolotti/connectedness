"""Mixed-frequency HAR (MHAR) lag construction and LASSO fit."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.linear_model import MultiTaskLasso, MultiTaskLassoCV
from sklearn.model_selection import KFold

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
    alpha_grid
        Candidate regularization strengths.
    max_iter, tol
        Solver parameters.
    n_jobs
        Parallelism for CV.
    seed
        Random state for the KFold split.
    fast
        If True, use a coarser CV (3 folds, 12 alphas) and looser solver
        tolerance — useful for rolling-window fits.
    """

    daily_lag: int = 1
    weekly_window: int = 7
    monthly_window: int = 30
    cv_folds: int = 5
    alpha_grid: tuple[float, ...] = field(
        default_factory=lambda: tuple(np.logspace(-4, 1, 60).tolist())
    )
    max_iter: int = 1_000_000
    tol: float = 1e-10
    n_jobs: int = -1
    seed: int = SEED
    fast: bool = False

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


@dataclass(frozen=True)
class MHARFit:
    """Result of a single MHAR-LASSO fit."""

    phi1: NDArray[np.float64]
    coef: NDArray[np.float64]
    intercept: NDArray[np.float64]
    sigma: NDArray[np.float64]
    alpha: float


def fit_mhar(
    X: NDArray[np.float64],
    Y: NDArray[np.float64],
    config: MHARConfig | None = None,
) -> MHARFit:
    """Fit MultiTaskLassoCV to MHAR lags and return the VAR(1)-equivalent ``Phi_1``.

    The reduced-form one-step companion matrix is
    ``Phi_1 = B_d + B_w / weekly_window + B_m / monthly_window``,
    obtained by collapsing the daily / weekly / monthly coefficient blocks.
    """
    cfg = config or MHARConfig()
    cv = KFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.seed)
    model = MultiTaskLassoCV(
        cv=cv,
        alphas=list(cfg.alpha_grid),
        max_iter=cfg.max_iter,
        tol=cfg.tol,
        random_state=cfg.seed,
        n_jobs=cfg.n_jobs,
    ).fit(X, Y)

    bd, bw, bm = np.split(model.coef_, 3, axis=1)
    phi1 = bd + bw / cfg.weekly_window + bm / cfg.monthly_window
    residuals = Y - (X @ model.coef_.T + model.intercept_)
    sigma = residuals.T @ residuals / residuals.shape[0]
    return MHARFit(
        phi1=phi1,
        coef=model.coef_,
        intercept=model.intercept_,
        sigma=sigma,
        alpha=float(model.alpha_),
    )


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
    bd, bw, bm = np.split(model.coef_, 3, axis=1)
    phi1 = bd + bw / cfg.weekly_window + bm / cfg.monthly_window
    residuals = Y - (X @ model.coef_.T + model.intercept_)
    sigma = residuals.T @ residuals / residuals.shape[0]
    return MHARFit(
        phi1=phi1,
        coef=model.coef_,
        intercept=model.intercept_,
        sigma=sigma,
        alpha=alpha,
    )


__all__ = [
    "SEED",
    "MHARConfig",
    "MHARFit",
    "build_lags",
    "fit_mhar",
    "fit_mhar_fixed_alpha",
]
