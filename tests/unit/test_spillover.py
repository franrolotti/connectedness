from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from connectedness import (
    DEFAULT_HORIZON,
    MHARConfig,
    build_lags,
    fevd_from_fit,
    fit_mhar,
    generalized_vd,
    rolling_spillover,
    static_spillover,
)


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


def test_static_theta_is_raw_and_normalizes_to_theta_normalized(
    daily_normal_panel: pd.DataFrame,
) -> None:
    result = static_spillover(daily_normal_panel, MHARConfig.fast_preset())
    assert result.horizon == DEFAULT_HORIZON == 10
    raw = result.theta
    np.testing.assert_allclose(
        raw / raw.sum(axis=1, keepdims=True), result.theta_normalized, atol=1e-12
    )
    # the generalized FEVD rows do not sum to one unless Sigma is diagonal
    assert not np.allclose(raw.sum(axis=1), 1.0)


def test_horizon_two_matches_first_lag_only_decomposition(
    daily_normal_panel: pd.DataFrame,
) -> None:
    """horizon=2 reproduces the pre-0.2 ``[I, Phi_1]`` decomposition."""
    cfg = MHARConfig.fast_preset()
    xy = build_lags(daily_normal_panel, cfg)
    x = xy.drop(columns=daily_normal_panel.columns).to_numpy()
    y = xy[daily_normal_panel.columns].to_numpy()
    fit = fit_mhar(x, y, cfg)
    _, legacy = generalized_vd([np.eye(3), fit.phi1], fit.sigma)
    _, new = fevd_from_fit(fit, horizon=2)
    np.testing.assert_allclose(new, legacy, atol=1e-14)

    result = static_spillover(daily_normal_panel, cfg, horizon=2)
    np.testing.assert_allclose(result.theta_normalized, legacy, atol=1e-12)


def test_horizon_changes_static_result(daily_normal_panel: pd.DataFrame) -> None:
    cfg = MHARConfig.fast_preset()
    r1 = static_spillover(daily_normal_panel, cfg, horizon=1)
    r10 = static_spillover(daily_normal_panel, cfg, horizon=10)
    assert r1.horizon == 1 and r10.horizon == 10
    assert 0.0 <= r10.tsi <= 100.0


@pytest.mark.parametrize("bad", [0, -1, 2.5, True])
def test_invalid_horizon_raises(daily_normal_panel: pd.DataFrame, bad: object) -> None:
    with pytest.raises(ValueError, match="horizon"):
        static_spillover(daily_normal_panel, MHARConfig.fast_preset(), horizon=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="horizon"):
        rolling_spillover(daily_normal_panel, window=120, horizon=bad)  # type: ignore[arg-type]


def test_rolling_horizon_is_used(daily_normal_panel: pd.DataFrame) -> None:
    cfg = MHARConfig.fast_preset()
    a = rolling_spillover(daily_normal_panel, window=120, config=cfg, alpha=0.01, horizon=2)
    b = rolling_spillover(daily_normal_panel, window=120, config=cfg, alpha=0.01, horizon=10)
    assert a.index.equals(b.index)
    assert not np.allclose(a["tsi"], b["tsi"])
