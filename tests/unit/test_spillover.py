from __future__ import annotations

import numpy as np
import pandas as pd

from connectedness import MHARConfig, rolling_spillover, static_spillover


def test_static_spillover_runs_and_returns_valid_tsi(daily_normal_panel: pd.DataFrame) -> None:
    cfg = MHARConfig.fast_preset()
    result = static_spillover(daily_normal_panel, cfg)
    assert 0.0 <= result.tsi <= 100.0
    assert result.theta_normalized.shape == (3, 3)
    np.testing.assert_allclose(result.theta_normalized.sum(axis=1), np.ones(3), atol=1e-10)
    assert set(result.directional_to.index) == set(daily_normal_panel.columns)


def test_rolling_spillover_shape(daily_normal_panel: pd.DataFrame) -> None:
    cfg = MHARConfig.fast_preset()
    window = 120
    out = rolling_spillover(daily_normal_panel, window=window, config=cfg)
    assert "tsi" in out.columns
    assert (out["tsi"] >= 0).all() and (out["tsi"] <= 100).all()
    assert len(out) <= len(daily_normal_panel) - window + 1
