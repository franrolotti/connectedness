from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from connectedness import load_long_prices, pivot_to_wide


@pytest.fixture()
def long_prices() -> pd.DataFrame:
    timestamps = pd.date_range("2024-01-01", periods=3, freq="h")
    return pd.DataFrame(
        {
            "timestamp": list(timestamps) * 2,
            "asset": ["ES"] * 3 + ["PT"] * 3,
            "price": [10.0, 11.0, 12.0, 20.0, 21.0, 22.0],
        }
    )


@pytest.mark.parametrize("suffix", [".csv", ".txt", ".CSV", ".parquet"])
def test_load_long_prices_round_trip(
    tmp_path: Path, long_prices: pd.DataFrame, suffix: str
) -> None:
    path = tmp_path / f"prices{suffix}"
    if suffix == ".parquet":
        pytest.importorskip("pyarrow")
        long_prices.to_parquet(path)
    else:
        long_prices.to_csv(path, index=False)

    loaded = load_long_prices(path)

    assert pd.api.types.is_datetime64_any_dtype(loaded["timestamp"])
    pd.testing.assert_frame_equal(loaded, long_prices, check_dtype=False)


def test_load_long_prices_custom_column_names(tmp_path: Path, long_prices: pd.DataFrame) -> None:
    renamed = long_prices.rename(
        columns={"timestamp": "datetime_utc", "asset": "market", "price": "eur_mwh"}
    )
    path = tmp_path / "prices.csv"
    renamed.to_csv(path, index=False)

    loaded = load_long_prices(
        str(path), time_col="datetime_utc", asset_col="market", price_col="eur_mwh"
    )

    assert pd.api.types.is_datetime64_any_dtype(loaded["datetime_utc"])
    wide = pivot_to_wide(loaded, time_col="datetime_utc", asset_col="market", price_col="eur_mwh")
    assert list(wide.columns) == ["ES", "PT"]


def test_load_long_prices_rejects_unknown_extension(tmp_path: Path) -> None:
    path = tmp_path / "prices.xlsx"
    path.write_text("")
    with pytest.raises(ValueError, match="Unsupported extension"):
        load_long_prices(path)


def test_load_long_prices_reports_missing_columns(
    tmp_path: Path, long_prices: pd.DataFrame
) -> None:
    path = tmp_path / "prices.csv"
    long_prices.drop(columns="price").to_csv(path, index=False)
    with pytest.raises(ValueError, match=r"Missing required columns: \['price'\]"):
        load_long_prices(path)


def test_pivot_to_wide_sorts_time_and_assets(long_prices: pd.DataFrame) -> None:
    shuffled = long_prices.sample(frac=1.0, random_state=0)

    wide = pivot_to_wide(shuffled)

    assert list(wide.columns) == ["ES", "PT"]
    assert wide.index.is_monotonic_increasing
    assert wide.loc[wide.index[0], "ES"] == 10.0
    assert wide.loc[wide.index[-1], "PT"] == 22.0
