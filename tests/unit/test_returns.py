from __future__ import annotations

import numpy as np
import pandas as pd

from connectedness import log_returns, simple_returns


def test_simple_returns_has_date_column(intraday_prices: pd.DataFrame) -> None:
    rets = simple_returns(intraday_prices)
    assert "date" in rets.columns
    assert len(rets) == len(intraday_prices) - 1


def test_simple_returns_matches_diff(intraday_prices: pd.DataFrame) -> None:
    rets = simple_returns(intraday_prices)
    expected = intraday_prices.diff().dropna()
    np.testing.assert_allclose(
        rets[expected.columns].to_numpy(), expected.to_numpy()
    )


def test_log_returns_drops_inf(intraday_prices: pd.DataFrame) -> None:
    prices = intraday_prices.copy()
    prices.iloc[5, 0] = -1.0
    rets = log_returns(prices)
    assert np.isfinite(rets.drop(columns="date").to_numpy()).all()
