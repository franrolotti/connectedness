from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from connectedness import (
    DEFAULT_HORIZON,
    MHARConfig,
    MHARFit,
    RollingSpilloverResult,
    build_lags,
    fevd_from_fit,
    fit_mhar,
    generalized_vd,
    rolling_spillover,
    spillover_metrics,
    static_spillover,
)
from connectedness import spillover as spillover_module
from connectedness.mhar import fit_mhar_fixed_alpha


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
    assert isinstance(out, RollingSpilloverResult)
    assert out.tsi.between(0, 100).all()
    burn_in = cfg.daily_lag + max(cfg.weekly_window, cfg.monthly_window) - 1
    assert len(out.tsi) == len(daily_normal_panel) - burn_in - window + 1
    assert out.tsi.index[0] == daily_normal_panel.index[burn_in + window - 1]
    assert out.tsi.index[-1] == daily_normal_panel.index[-1]
    assert out.window == window
    assert out.horizon == DEFAULT_HORIZON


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
    assert a.tsi.index.equals(b.tsi.index)
    assert not np.allclose(a.tsi, b.tsi)


def test_rolling_window_uses_exactly_window_observations(
    daily_normal_panel: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each rolling regression is estimated on ``window`` rows (#12)."""
    sizes: list[int] = []

    def spy(x: np.ndarray, y: np.ndarray, alpha: float, cfg: MHARConfig) -> MHARFit:
        sizes.append(x.shape[0])
        assert y.shape[0] == x.shape[0]
        return fit_mhar_fixed_alpha(x, y, alpha, cfg)

    monkeypatch.setattr(spillover_module, "fit_mhar_fixed_alpha", spy)
    out = rolling_spillover(
        daily_normal_panel, window=100, config=MHARConfig.fast_preset(), alpha=0.05
    )
    assert sizes == [100] * len(out.tsi)


def test_rolling_window_matches_fit_on_full_sample_lags(daily_var_panel: pd.DataFrame) -> None:
    """A window regresses the slice of the full-sample design, lags from earlier data."""
    cfg = MHARConfig.fast_preset()
    window, alpha = 150, 0.02
    out = rolling_spillover(daily_var_panel, window=window, config=cfg, alpha=alpha)

    xy = build_lags(daily_var_panel, cfg)
    x = xy.drop(columns=daily_var_panel.columns).to_numpy()
    y = xy[daily_var_panel.columns].to_numpy()
    for start in (0, 57, len(xy) - window):
        fit = fit_mhar_fixed_alpha(x[start : start + window], y[start : start + window], alpha, cfg)
        _, theta = fevd_from_fit(fit, DEFAULT_HORIZON)
        tsi, to_, from_, net_ = spillover_metrics(theta, list(daily_var_panel.columns))
        date = xy.index[start + window - 1]
        assert out.tsi[date] == pytest.approx(tsi, abs=1e-10)
        np.testing.assert_allclose(out.directional_to.loc[date], to_, atol=1e-10)
        np.testing.assert_allclose(out.directional_from.loc[date], from_, atol=1e-10)
        np.testing.assert_allclose(out.net.loc[date], net_, atol=1e-10)
        np.testing.assert_allclose(
            out.pairwise.loc[date].to_numpy().reshape(3, 3), 100 * theta, atol=1e-10
        )


def test_rolling_directional_and_pairwise_are_consistent(daily_var_panel: pd.DataFrame) -> None:
    out = rolling_spillover(
        daily_var_panel, window=150, config=MHARConfig.fast_preset(), alpha=0.02
    )
    names = list(daily_var_panel.columns)
    n = len(names)
    for frame in (out.directional_to, out.directional_from, out.net, out.pairwise):
        assert frame.index.equals(out.tsi.index)
    assert list(out.net.columns) == names
    assert out.pairwise.columns.names == ["to", "from"]
    np.testing.assert_allclose(out.directional_to.sum(axis=1) / n, out.tsi, atol=1e-10)
    np.testing.assert_allclose(out.directional_from.sum(axis=1) / n, out.tsi, atol=1e-10)
    np.testing.assert_allclose(out.net, out.directional_to - out.directional_from, atol=1e-10)
    np.testing.assert_allclose(out.pairwise.T.groupby(level="to").sum().T, 100.0, atol=1e-8)
    from_m1 = out.pairwise.xs("M1", axis=1, level="to").drop(columns="M1").sum(axis=1)
    np.testing.assert_allclose(from_m1, out.directional_from["M1"], atol=1e-10)
    to_m1 = out.pairwise.xs("M1", axis=1, level="from").drop(columns="M1").sum(axis=1)
    np.testing.assert_allclose(to_m1, out.directional_to["M1"], atol=1e-10)


def test_rolling_and_static_use_same_alpha_by_default(daily_var_panel: pd.DataFrame) -> None:
    """Standalone rolling selects alpha exactly as static_spillover does (#12)."""
    static = static_spillover(daily_var_panel)
    rolling = rolling_spillover(daily_var_panel, window=len(daily_var_panel) - 32)
    assert len(rolling.tsi) == 3
    assert rolling.alpha == static.alpha


def test_rolling_returns_explicit_alpha(daily_normal_panel: pd.DataFrame) -> None:
    out = rolling_spillover(
        daily_normal_panel, window=300, config=MHARConfig.fast_preset(), alpha=0.123
    )
    assert out.alpha == 0.123


@pytest.mark.parametrize("bad", [0, -5, 2.5, True])
def test_invalid_window_raises(daily_normal_panel: pd.DataFrame, bad: object) -> None:
    with pytest.raises(ValueError, match="window"):
        rolling_spillover(daily_normal_panel, window=bad, alpha=0.1)  # type: ignore[arg-type]


@pytest.mark.parametrize("small", [1, 2, 10])
def test_window_not_larger_than_parameters_raises(
    daily_normal_panel: pd.DataFrame, small: int
) -> None:
    # 3 markets -> 9 lagged regressors + intercept = 10 parameters per equation
    with pytest.raises(ValueError, match="too small"):
        rolling_spillover(daily_normal_panel, window=small, alpha=0.01)


def test_minimum_window_runs(daily_normal_panel: pd.DataFrame) -> None:
    out = rolling_spillover(daily_normal_panel, window=11, alpha=0.01)
    assert out.tsi.notna().all()


def test_window_longer_than_sample_raises(daily_normal_panel: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="exceeds"):
        rolling_spillover(daily_normal_panel, window=len(daily_normal_panel) - 29, alpha=0.1)


def test_rolling_parallel_matches_serial(daily_var_panel: pd.DataFrame) -> None:
    pytest.importorskip("joblib")
    cfg = MHARConfig.fast_preset()
    serial = rolling_spillover(daily_var_panel, window=400, config=cfg, alpha=0.02)
    parallel = rolling_spillover(daily_var_panel, window=400, config=cfg, alpha=0.02, n_jobs=2)
    pd.testing.assert_frame_equal(serial.pairwise, parallel.pairwise)
    pd.testing.assert_series_equal(serial.tsi, parallel.tsi)


def test_static_and_rolling_spillover_run_with_timeseries_cv(
    daily_normal_panel: pd.DataFrame,
) -> None:
    cfg = dataclasses.replace(MHARConfig.fast_preset(), cv_strategy="timeseries")
    static = static_spillover(daily_normal_panel, cfg)
    assert 0.0 <= static.tsi <= 100.0
    np.testing.assert_allclose(static.theta_normalized.sum(axis=1), np.ones(3), atol=1e-10)
    rolling = rolling_spillover(daily_normal_panel, window=120, config=cfg)
    assert rolling.alpha == static.alpha
    assert rolling.tsi.between(0.0, 100.0).all()
