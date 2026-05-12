from __future__ import annotations

import numpy as np

from connectedness import generalized_vd, spillover_metrics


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
