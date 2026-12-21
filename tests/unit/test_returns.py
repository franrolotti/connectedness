from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import connectedness
from connectedness import (
    MHARConfig,
    SpilloverPipeline,
    log_returns,
    pct_returns,
    price_differences,
    simple_returns,
)


def _values(changes: pd.DataFrame) -> np.ndarray:
    return changes.drop(columns="date").to_numpy()


def test_price_differences_has_date_column(intraday_prices: pd.DataFrame) -> None:
    diffs = price_differences(intraday_prices)
    assert "date" in diffs.columns
    assert len(diffs) == len(intraday_prices) - 1


def test_price_differences_matches_diff(intraday_prices: pd.DataFrame) -> None:
    diffs = price_differences(intraday_prices)
    expected = intraday_prices.diff().dropna()
    np.testing.assert_allclose(_values(diffs), expected.to_numpy())


def test_price_differences_handles_non_positive_prices(intraday_prices: pd.DataFrame) -> None:
    prices = intraday_prices.copy()
    prices.iloc[5, 0] = 0.0
    prices.iloc[6, 0] = -10.0
    diffs = price_differences(prices)
    assert len(diffs) == len(prices) - 1
    np.testing.assert_allclose(_values(diffs), prices.diff().dropna().to_numpy())


def test_price_differences_sorts_index(intraday_prices: pd.DataFrame) -> None:
    shuffled = intraday_prices.sample(frac=1.0, random_state=0)
    pd.testing.assert_frame_equal(
        price_differences(shuffled), price_differences(intraday_prices), check_freq=False
    )


def test_overnight_change_is_assigned_to_new_day() -> None:
    idx = pd.DatetimeIndex(
        ["2024-01-01 22:00", "2024-01-01 23:00", "2024-01-02 00:00", "2024-01-02 01:00"]
    )
    prices = pd.DataFrame({"A": [1.0, 2.0, 5.0, 4.0]}, index=idx)
    diffs = price_differences(prices)
    assert diffs.index[1] == pd.Timestamp("2024-01-02 00:00")
    assert diffs["A"].iloc[1] == 3.0  # spans 23:00 of day 1 -> 00:00 of day 2
    assert diffs["date"].iloc[1] == pd.Timestamp("2024-01-02")
    assert (diffs["date"] == pd.Timestamp("2024-01-02")).sum() == 2


def test_log_returns_matches_definition(intraday_prices: pd.DataFrame) -> None:
    rets = log_returns(intraday_prices)
    expected = np.log(intraday_prices).diff().dropna()
    np.testing.assert_allclose(_values(rets), expected.to_numpy())


@pytest.mark.parametrize("func", [log_returns, pct_returns])
@pytest.mark.parametrize("bad_price", [0.0, -10.0])
def test_ratio_returns_reject_non_positive_prices(
    intraday_prices: pd.DataFrame,
    func,  # type: ignore[no-untyped-def]
    bad_price: float,
) -> None:
    prices = intraday_prices.copy()
    prices.iloc[5, 0] = bad_price
    with pytest.raises(ValueError, match="strictly positive"):
        func(prices)


@pytest.mark.parametrize("func", [log_returns, pct_returns])
def test_ratio_returns_allow_missing_prices(
    intraday_prices: pd.DataFrame,
    func,  # type: ignore[no-untyped-def]
) -> None:
    prices = intraday_prices.copy()
    prices.iloc[5, 0] = np.nan
    rets = func(prices)
    assert np.isfinite(_values(rets)).all()


def test_pct_returns_matches_definition(intraday_prices: pd.DataFrame) -> None:
    rets = pct_returns(intraday_prices)
    expected = (intraday_prices / intraday_prices.shift(1) - 1.0).dropna()
    np.testing.assert_allclose(_values(rets), expected.to_numpy())
    assert "date" in rets.columns


def test_simple_returns_is_deprecated_alias(intraday_prices: pd.DataFrame) -> None:
    with pytest.warns(FutureWarning, match="price_differences"):
        rets = simple_returns(intraday_prices)
    pd.testing.assert_frame_equal(rets, price_differences(intraday_prices))


def test_no_public_returns_function_computes_differences(intraday_prices: pd.DataFrame) -> None:
    diffs = _values(price_differences(intraday_prices))
    for name in connectedness.__all__:
        if not name.endswith("_returns") or name == "simple_returns":
            continue
        out = _values(getattr(connectedness, name)(intraday_prices))
        assert not np.allclose(out, diffs), name


@pytest.mark.parametrize(
    ("transform", "func"),
    [("diff", price_differences), ("log", log_returns), ("pct", pct_returns)],
)
def test_pipeline_returns_option(intraday_prices: pd.DataFrame, transform: str, func) -> None:  # type: ignore[no-untyped-def]
    pipe = SpilloverPipeline(
        intraday_prices,
        measures=("revar",),
        config=MHARConfig.fast_preset(),
        returns=transform,  # type: ignore[arg-type]
    ).compute_returns()
    pd.testing.assert_frame_equal(pipe._rets, func(intraday_prices))


def test_pipeline_default_is_price_differences(intraday_prices: pd.DataFrame) -> None:
    pipe = SpilloverPipeline(intraday_prices).compute_returns()
    pd.testing.assert_frame_equal(pipe._rets, price_differences(intraday_prices))


@pytest.mark.parametrize("transform", ["log", "pct"])
def test_pipeline_ratio_returns_reject_negative_prices(
    intraday_prices: pd.DataFrame, transform: str
) -> None:
    prices = intraday_prices.copy()
    prices.iloc[5, 0] = -10.0
    pipe = SpilloverPipeline(prices, returns=transform)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strictly positive"):
        pipe.compute_returns()


@pytest.mark.parametrize("bad", ["simple", ["log"], {"log": 1}, None, 1])
def test_pipeline_rejects_unknown_returns(intraday_prices: pd.DataFrame, bad: object) -> None:
    with pytest.raises(ValueError, match="returns transform"):
        SpilloverPipeline(intraday_prices, returns=bad)  # type: ignore[arg-type]
