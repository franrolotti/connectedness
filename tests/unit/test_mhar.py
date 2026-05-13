from __future__ import annotations

import pandas as pd

from connectedness import MHARConfig, build_lags, fit_mhar


def test_build_lags_block_structure() -> None:
    df = pd.DataFrame(
        {"a": range(60), "b": range(60, 120)},
        index=pd.date_range("2024-01-01", periods=60),
    )
    out = build_lags(df, MHARConfig())
    expected = {*df.columns, "a_lag1", "b_lag1", "a_wavg", "b_wavg", "a_mavg", "b_mavg"}
    assert expected <= set(out.columns)
    assert len(out) == 60 - 30  # monthly_window dictates dropna depth


def test_fit_mhar_returns_phi1_with_correct_shape(daily_normal_panel: pd.DataFrame) -> None:
    cfg = MHARConfig.fast_preset()
    xy = build_lags(daily_normal_panel, cfg)
    x = xy.drop(columns=daily_normal_panel.columns).to_numpy()
    y = xy[daily_normal_panel.columns].to_numpy()
    fit = fit_mhar(x, y, cfg)
    n = daily_normal_panel.shape[1]
    assert fit.phi1.shape == (n, n)
    assert fit.sigma.shape == (n, n)
    assert fit.alpha > 0
