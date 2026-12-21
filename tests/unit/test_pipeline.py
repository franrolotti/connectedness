from __future__ import annotations

import numpy as np
import pandas as pd

from connectedness import MHARConfig, SpilloverPipeline


def test_pipeline_end_to_end_with_horizon(intraday_prices: pd.DataFrame) -> None:
    result = (
        SpilloverPipeline(
            intraday_prices,
            measures=("revar",),
            config=MHARConfig.fast_preset(),
            horizon=5,
        )
        .fit_static()
        .fit_rolling(window=40)
        .run()
    )
    static = result.static["revar"]
    assert static.horizon == 5
    assert 0.0 <= static.tsi <= 100.0
    np.testing.assert_allclose(static.theta_normalized.sum(axis=1), 1.0, atol=1e-10)
    rolling = result.rolling["revar"]
    assert not rolling.tsi.empty
    assert rolling.tsi.between(0, 100).all()
    assert rolling.horizon == 5
    assert rolling.window == 40
    assert rolling.alpha == static.alpha


def test_pipeline_rejects_invalid_horizon(intraday_prices: pd.DataFrame) -> None:
    import pytest

    with pytest.raises(ValueError, match="horizon"):
        SpilloverPipeline(intraday_prices, horizon=0)


def test_run_without_explicit_pit_transforms_every_column(
    intraday_prices: pd.DataFrame,
) -> None:
    from connectedness import pit_transform

    result = SpilloverPipeline(
        intraday_prices, measures=("revar", "recov"), config=MHARConfig.fast_preset()
    ).run()
    for name in ("revar", "recov"):
        raw = getattr(result.measures, name)
        pd.testing.assert_frame_equal(result.transformed[name], pit_transform(raw))


def test_readme_quickstart_attributes(intraday_prices: pd.DataFrame) -> None:
    """Guard the attribute paths used in the README quickstart."""
    result = (
        SpilloverPipeline(intraday_prices, config=MHARConfig.fast_preset(), horizon=10)
        .compute_returns()
        .compute_realized_measures()
        .force_pit()
        .fit_static()
        .fit_rolling(window=40)
        .run()
    )
    for name in ("revar", "recov", "recov_pos", "recov_neg"):
        static = result.static[name]
        assert static.tsi >= 0.0
        assert static.directional_to.notna().all()
        assert static.directional_from.notna().all()
        assert "Directional FROM others" in static.table.columns
        rolling = result.rolling[name]
        assert rolling.tsi.notna().all()
        assert list(rolling.net.columns) == list(static.net.index)
