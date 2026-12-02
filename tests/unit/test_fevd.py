from __future__ import annotations

import numpy as np
import pytest

from connectedness import generalized_vd, ma_coefficients, spillover_metrics


def test_normalized_fevd_rows_sum_to_one() -> None:
    rng = np.random.default_rng(0)
    n = 4
    phi1 = 0.3 * rng.normal(size=(n, n))
    sigma = np.eye(n) + 0.1 * rng.normal(size=(n, n))
    sigma = sigma @ sigma.T
    _, theta_tilde = generalized_vd([np.eye(n), phi1], sigma)
    np.testing.assert_allclose(theta_tilde.sum(axis=1), np.ones(n), atol=1e-10)


def test_tsi_in_zero_to_hundred() -> None:
    rng = np.random.default_rng(1)
    n = 5
    phi1 = 0.2 * rng.normal(size=(n, n))
    sigma = np.eye(n) + 0.1 * rng.normal(size=(n, n))
    sigma = sigma @ sigma.T
    _, theta_tilde = generalized_vd([np.eye(n), phi1], sigma)
    tsi, to_, from_, net_ = spillover_metrics(theta_tilde)
    assert 0.0 <= tsi <= 100.0
    np.testing.assert_allclose(to_.sum(), from_.sum(), atol=1e-10)
    np.testing.assert_allclose(net_.sum(), 0.0, atol=1e-10)


def test_diagonal_sigma_yields_zero_off_diagonal_spillover() -> None:
    n = 3
    phi1 = np.zeros((n, n))  # no dynamics
    sigma = np.diag([1.0, 2.0, 3.0])
    _, theta_tilde = generalized_vd([np.eye(n), phi1], sigma)
    np.testing.assert_allclose(theta_tilde, np.eye(n), atol=1e-10)
    tsi, *_ = spillover_metrics(theta_tilde)
    assert tsi == 0.0


def _reference_gvd(
    impulse_responses: list[np.ndarray], sigma: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Element-wise KPS formula, kept as an independent reference."""
    n = sigma.shape[0]
    eye = np.eye(n)
    theta = np.zeros((n, n))
    for i in range(n):
        denom = sum(eye[i] @ a @ sigma @ a.T @ eye[i] for a in impulse_responses)
        for j in range(n):
            numer = sum((eye[i] @ a @ sigma @ eye[j]) ** 2 for a in impulse_responses)
            theta[i, j] = numer / sigma[j, j] / denom
    return theta, theta / theta.sum(axis=1, keepdims=True)


def _random_var(n: int, p: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = 0.3 / p * rng.normal(size=(p, n, n))
    b = rng.normal(size=(n, n))
    return a, b @ b.T + 0.1 * np.eye(n)


def test_generalized_vd_matches_elementwise_reference() -> None:
    a, sigma = _random_var(n=4, p=3, seed=7)
    psi = ma_coefficients(a, horizon=10)
    theta, theta_tilde = generalized_vd(psi, sigma)
    ref_theta, ref_tilde = _reference_gvd(psi, sigma)
    np.testing.assert_allclose(theta, ref_theta, rtol=1e-12)
    np.testing.assert_allclose(theta_tilde, ref_tilde, rtol=1e-12)


def test_ma_coefficients_var1_are_matrix_powers() -> None:
    a, _ = _random_var(n=3, p=1, seed=3)
    psi = ma_coefficients(a, horizon=6)
    assert len(psi) == 6
    for h, m in enumerate(psi):
        np.testing.assert_allclose(m, np.linalg.matrix_power(a[0], h), atol=1e-14)


def test_ma_coefficients_match_statsmodels() -> None:
    from statsmodels.tsa.vector_ar.var_model import ma_rep

    a, _ = _random_var(n=3, p=4, seed=11)
    psi = ma_coefficients(a, horizon=12)
    np.testing.assert_allclose(np.asarray(psi), ma_rep(a, maxn=11), atol=1e-14)


def test_horizon_one_is_impact_only() -> None:
    a, _ = _random_var(n=3, p=2, seed=5)
    psi = ma_coefficients(a, horizon=1)
    assert len(psi) == 1
    np.testing.assert_array_equal(psi[0], np.eye(3))


def test_ma_coefficients_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="horizon"):
        ma_coefficients(np.zeros((1, 2, 2)), horizon=0)
    with pytest.raises(ValueError, match="shape"):
        ma_coefficients(np.zeros((2, 2)), horizon=3)


def test_generalized_vd_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="impulse_responses"):
        generalized_vd([np.eye(3)], np.eye(2))
