from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from connectedness import (
    DEFAULT_HORIZON,
    MHARConfig,
    MHARFit,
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
    daily_var_panel: pd.DataFrame,
) -> None:
    result = static_spillover(daily_var_panel, MHARConfig.fast_preset())
    assert result.horizon == DEFAULT_HORIZON == 10
    raw = result.theta
    np.testing.assert_allclose(
        raw / raw.sum(axis=1, keepdims=True), result.theta_normalized, atol=1e-12
    )
    # with correlated shocks the generalized FEVD rows do not sum to one
    assert not np.allclose(raw.sum(axis=1), 1.0, atol=1e-3)


def _fit(df: pd.DataFrame, cfg: MHARConfig) -> MHARFit:
    xy = build_lags(df, cfg)
    x = xy.drop(columns=df.columns).to_numpy()
    y = xy[df.columns].to_numpy()
    return fit_mhar(x, y, cfg)


def test_var_panel_has_nontrivial_dynamics(daily_var_panel: pd.DataFrame) -> None:
    """Guard: the horizon tests below are vacuous if the LASSO zeroes everything."""
    fit = _fit(daily_var_panel, MHARConfig.fast_preset())
    assert np.abs(fit.var_coefs[1:]).max() > 1e-3  # lags beyond the first matter
    assert np.abs(fit.phi1 - np.diag(np.diag(fit.phi1))).max() > 1e-2


def test_horizon_two_matches_first_lag_only_decomposition(
    daily_var_panel: pd.DataFrame,
) -> None:
    """horizon=2 reproduces the pre-0.2 ``[I, Phi_1]`` decomposition."""
    cfg = MHARConfig.fast_preset()
    fit = _fit(daily_var_panel, cfg)
    _, legacy = generalized_vd([np.eye(3), fit.phi1], fit.sigma)
    _, new = fevd_from_fit(fit, horizon=2)
    np.testing.assert_allclose(new, legacy, atol=1e-14)

    result = static_spillover(daily_var_panel, cfg, horizon=2)
    np.testing.assert_allclose(result.theta_normalized, legacy, atol=1e-12)


def test_horizon_changes_static_result(daily_var_panel: pd.DataFrame) -> None:
    cfg = MHARConfig.fast_preset()
    tsi = {h: static_spillover(daily_var_panel, cfg, horizon=h).tsi for h in (1, 2, 10)}
    assert all(0.0 <= v <= 100.0 for v in tsi.values())
    assert len({round(v, 6) for v in tsi.values()}) == 3
    # with cross-dynamics, connectedness grows as the horizon lengthens
    assert tsi[1] < tsi[2] < tsi[10]


@pytest.mark.parametrize("bad", [0, -1, 2.5, True])
def test_invalid_horizon_raises(daily_normal_panel: pd.DataFrame, bad: object) -> None:
    with pytest.raises(ValueError, match="horizon"):
        static_spillover(daily_normal_panel, MHARConfig.fast_preset(), horizon=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="horizon"):
        rolling_spillover(daily_normal_panel, window=120, horizon=bad)  # type: ignore[arg-type]


def test_rolling_horizon_is_used(daily_var_panel: pd.DataFrame) -> None:
    cfg = MHARConfig.fast_preset()
    a = rolling_spillover(daily_var_panel, window=150, config=cfg, horizon=2)
    b = rolling_spillover(daily_var_panel, window=150, config=cfg, horizon=10)
    assert a.index.equals(b.index)
    assert not np.allclose(a["tsi"], b["tsi"])
