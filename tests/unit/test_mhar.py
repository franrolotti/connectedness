from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold, TimeSeriesSplit

from connectedness import MHARConfig, build_lags, fit_mhar, mhar_var_coefficients
from connectedness import mhar as mhar_module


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


def test_var_coefficients_block_structure() -> None:
    rng = np.random.default_rng(0)
    n = 3
    coef = rng.normal(size=(n, 3 * n))
    bd, bw, bm = np.split(coef, 3, axis=1)
    a = mhar_var_coefficients(coef, MHARConfig())
    assert a.shape == (30, n, n)
    np.testing.assert_allclose(a[0], bd + bw / 7 + bm / 30)
    for j in range(1, 7):
        np.testing.assert_allclose(a[j], bw / 7 + bm / 30)
    for j in range(7, 30):
        np.testing.assert_allclose(a[j], bm / 30)
    np.testing.assert_allclose(a.sum(axis=0), bd + bw + bm)


def test_var_coefficients_respect_daily_lag_offset() -> None:
    rng = np.random.default_rng(1)
    cfg = MHARConfig(daily_lag=2, weekly_window=5, monthly_window=22)
    coef = rng.normal(size=(2, 6))
    a = mhar_var_coefficients(coef, cfg)
    assert a.shape == (2 + 22 - 1, 2, 2)
    np.testing.assert_array_equal(a[0], np.zeros((2, 2)))


@pytest.mark.parametrize(
    "cfg",
    [MHARConfig(), MHARConfig(daily_lag=2, weekly_window=5, monthly_window=22)],
)
def test_var_representation_reproduces_mhar_fitted_values(cfg: MHARConfig) -> None:
    """sum_j A_j y_{t-j} must equal the MHAR design-matrix prediction."""
    rng = np.random.default_rng(2)
    n, t = 3, 120
    df = pd.DataFrame(rng.normal(size=(t, n)), columns=list("abc"))
    coef = rng.normal(size=(n, 3 * n))
    xy = build_lags(df, cfg)
    x = xy.drop(columns=df.columns).to_numpy()
    mhar_pred = x @ coef.T

    a = mhar_var_coefficients(coef, cfg)
    y = df.to_numpy()
    var_pred = np.stack([sum(a[j] @ y[i - j - 1] for j in range(a.shape[0])) for i in xy.index])
    np.testing.assert_allclose(var_pred, mhar_pred, atol=1e-12)


def test_var_coefficients_rejects_bad_shape() -> None:
    with pytest.raises(ValueError, match="3N"):
        mhar_var_coefficients(np.zeros((3, 6)))


def test_fit_exposes_var_coefs(daily_normal_panel: pd.DataFrame) -> None:
    cfg = MHARConfig.fast_preset()
    xy = build_lags(daily_normal_panel, cfg)
    x = xy.drop(columns=daily_normal_panel.columns).to_numpy()
    y = xy[daily_normal_panel.columns].to_numpy()
    fit = fit_mhar(x, y, cfg)
    np.testing.assert_array_equal(fit.phi1, fit.var_coefs[0])
    np.testing.assert_allclose(fit.var_coefs, mhar_var_coefficients(fit.coef, cfg))


def test_cv_strategy_defaults_to_kfold() -> None:
    assert MHARConfig().cv_strategy == "kfold"
    assert MHARConfig.fast_preset().cv_strategy == "kfold"


def test_cv_strategy_rejects_unknown_value() -> None:
    with pytest.raises(ValueError, match="cv_strategy"):
        MHARConfig(cv_strategy="shuffle")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [("kfold", KFold), ("timeseries", TimeSeriesSplit)],
)
def test_fit_mhar_uses_requested_cv_splitter(
    daily_normal_panel: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    strategy: str,
    expected: type,
) -> None:
    seen: list[object] = []
    original = mhar_module.MultiTaskLassoCV

    def spy(*args: object, **kwargs: object) -> object:
        seen.append(kwargs["cv"])
        return original(*args, **kwargs)

    monkeypatch.setattr(mhar_module, "MultiTaskLassoCV", spy)
    cfg = dataclasses.replace(MHARConfig.fast_preset(), cv_strategy=strategy)
    xy = build_lags(daily_normal_panel, cfg)
    x = xy.drop(columns=daily_normal_panel.columns).to_numpy()
    y = xy[daily_normal_panel.columns].to_numpy()
    fit = fit_mhar(x, y, cfg)
    assert len(seen) == 1
    assert isinstance(seen[0], expected)
    assert seen[0].get_n_splits() == cfg.cv_folds  # type: ignore[attr-defined]
    assert fit.alpha in cfg.alpha_grid


def test_make_fit_raises_on_non_finite_residuals() -> None:
    n = 2
    x = np.full((10, 3 * n), 1e200)
    y = np.zeros((10, n))
    coef = np.full((n, 3 * n), 1e200)
    with pytest.raises(FloatingPointError, match="not finite"):
        mhar_module._make_fit(x, y, coef, np.zeros(n), 0.1, MHARConfig())
