"""Shared fixtures: deterministic synthetic price/return panels."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

SEED = 12345
N_MARKETS = 3
N_DAYS = 80
TICKS_PER_DAY = 24
MARKETS = [f"M{i}" for i in range(N_MARKETS)]


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    return np.random.default_rng(SEED)


@pytest.fixture()
def intraday_returns() -> pd.DataFrame:
    """Synthetic intraday returns with mild cross-market correlation."""
    rng = np.random.default_rng(SEED)
    timestamps = pd.date_range("2024-01-01", periods=N_DAYS * TICKS_PER_DAY, freq="h")
    base = rng.normal(size=(N_DAYS * TICKS_PER_DAY, N_MARKETS))
    common = rng.normal(size=(N_DAYS * TICKS_PER_DAY, 1))
    rets = 0.7 * base + 0.3 * common
    df = pd.DataFrame(rets, index=timestamps, columns=MARKETS)
    df["date"] = pd.to_datetime(df.index).normalize()
    return df


@pytest.fixture()
def intraday_prices() -> pd.DataFrame:
    """Synthetic intraday prices = cumulative sum of small returns from a fixed start."""
    rng = np.random.default_rng(SEED)
    timestamps = pd.date_range("2024-01-01", periods=N_DAYS * TICKS_PER_DAY, freq="h")
    rets = rng.normal(scale=0.5, size=(N_DAYS * TICKS_PER_DAY, N_MARKETS))
    prices = 50.0 + np.cumsum(rets, axis=0)
    return pd.DataFrame(prices, index=timestamps, columns=MARKETS)


@pytest.fixture()
def daily_normal_panel() -> pd.DataFrame:
    """Daily Gaussian panel used as a stand-in for PIT-transformed measures."""
    rng = np.random.default_rng(SEED)
    n = 400
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame(rng.normal(size=(n, N_MARKETS)), index=dates, columns=MARKETS)


@pytest.fixture(scope="session")
def daily_var_panel() -> pd.DataFrame:
    """Daily panel from a persistent VAR(1) with cross-dynamics and correlated shocks.

    Unlike ``daily_normal_panel`` the LASSO keeps non-zero coefficients here,
    so results genuinely depend on the forecast horizon.
    """
    rng = np.random.default_rng(SEED)
    n, burn = 500, 200
    a = np.array([[0.5, 0.3, 0.0], [0.0, 0.4, 0.3], [0.2, 0.0, 0.5]])
    chol = np.linalg.cholesky(np.array([[1.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 1.0]]))
    y = np.zeros((n + burn, N_MARKETS))
    for t in range(1, n + burn):
        y[t] = a @ y[t - 1] + chol @ rng.normal(size=N_MARKETS)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame(y[burn:], index=dates, columns=MARKETS)
