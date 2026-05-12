from __future__ import annotations

import numpy as np
import pandas as pd

from connectedness import (
    compute_realized_measures,
    realized_covariance,
    realized_semicov,
    vech_frame,
)


def test_recov_is_pos_plus_neg(intraday_returns: pd.DataFrame) -> None:
    """ReCov = ReCov+ + ReCov- on each day, entry-wise."""
    cov = realized_covariance(intraday_returns)
    pos, neg = realized_semicov(intraday_returns)
    for d in cov:
        np.testing.assert_allclose(
            cov[d].to_numpy(),
            pos[d].to_numpy() + neg[d].to_numpy(),
            atol=1e-10,
        )


def test_realized_covariance_is_symmetric(intraday_returns: pd.DataFrame) -> None:
    cov = realized_covariance(intraday_returns)
    for d, mat in cov.items():
        m = mat.to_numpy()
        assert np.allclose(m, m.T), f"Asymmetric covariance on {d}"


def test_vech_frame_has_expected_columns(intraday_returns: pd.DataFrame) -> None:
    cov = realized_covariance(intraday_returns)
    vech = vech_frame(cov)
    n = len(next(iter(cov.values())).columns)
    expected_cols = n * (n + 1) // 2
    assert vech.shape[1] == expected_cols
    assert vech.shape[0] == len(cov)


def test_compute_realized_measures_consistency(intraday_returns: pd.DataFrame) -> None:
    rm = compute_realized_measures(intraday_returns)
    assert rm.revar.shape[1] == 3
    assert rm.recov.shape == rm.recov_pos.shape == rm.recov_neg.shape
    np.testing.assert_allclose(
        rm.recov.to_numpy(),
        rm.recov_pos.to_numpy() + rm.recov_neg.to_numpy(),
        atol=1e-10,
    )
