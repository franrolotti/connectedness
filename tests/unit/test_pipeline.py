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
    assert not rolling.empty
    assert rolling["tsi"].between(0, 100).all()


def test_pipeline_rejects_invalid_horizon(intraday_prices: pd.DataFrame) -> None:
    import pytest

    with pytest.raises(ValueError, match="horizon"):
        SpilloverPipeline(intraday_prices, horizon=0)
