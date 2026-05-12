from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from connectedness import generalized_vd, spillover_metrics


@settings(max_examples=30, deadline=None)
@given(
    n=st.integers(min_value=2, max_value=6),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_normalized_fevd_rows_sum_to_one(n: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    phi1 = 0.2 * rng.normal(size=(n, n))
    a = rng.normal(size=(n, n))
    sigma = a @ a.T + 0.1 * np.eye(n)
    _, theta_tilde = generalized_vd([np.eye(n), phi1], sigma)
    np.testing.assert_allclose(theta_tilde.sum(axis=1), np.ones(n), atol=1e-9)
    tsi, *_ = spillover_metrics(theta_tilde)
    assert 0.0 <= tsi <= 100.0


@settings(max_examples=20, deadline=None)
@given(
    arr=hnp.arrays(
        dtype=np.float64,
        shape=hnp.array_shapes(min_dims=2, max_dims=2, min_side=2, max_side=5),
        elements=st.floats(min_value=-5, max_value=5, allow_nan=False, allow_infinity=False),
    ),
)
def test_diagonal_sigma_gives_zero_spillovers(arr: np.ndarray) -> None:
    n = arr.shape[1]
    phi1 = np.zeros((n, n))
    sigma = np.diag(np.abs(arr[0]) + 1.0)
    _, theta_tilde = generalized_vd([np.eye(n), phi1], sigma)
    tsi, *_ = spillover_metrics(theta_tilde)
    assert tsi == 0.0
