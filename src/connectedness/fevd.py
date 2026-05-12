"""Generalized forecast-error variance decomposition (Koop-Pesaran-Shin)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def generalized_vd(
    impulse_responses: Sequence[NDArray[np.float64]],
    sigma: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute the generalized variance decomposition.

    Implements the Koop-Pesaran-Shin (KPS) generalized FEVD used by
    Diebold and Yilmaz (2012). Given a sequence of moving-average
    coefficient matrices ``A_0, A_1, ..., A_{H-1}`` and the residual
    covariance ``Sigma``, returns the raw decomposition ``theta`` and
    its row-normalized counterpart ``theta_tilde``.

    Parameters
    ----------
    impulse_responses
        Sequence of ``(N, N)`` matrices. For an MHAR/VAR(1) approximation,
        pass ``[I, Phi_1]``.
    sigma
        Residual covariance matrix, shape ``(N, N)``.

    Returns
    -------
    theta : np.ndarray
        Raw KPS variance decomposition, shape ``(N, N)``.
    theta_tilde : np.ndarray
        Row-normalized decomposition: ``theta_tilde[i, j] = theta[i, j] /
        sum_k theta[i, k]``, so rows sum to 1.
    """
    sigma = np.asarray(sigma, dtype=np.float64)
    n = sigma.shape[0]
    if sigma.shape != (n, n):
        raise ValueError(f"sigma must be square, got {sigma.shape}")

    inv_sigma_diag = 1.0 / np.diag(sigma)
    theta = np.zeros((n, n), dtype=np.float64)
    eye = np.eye(n)

    for i in range(n):
        ei = eye[i]
        denom = sum(ei @ A @ sigma @ A.T @ ei for A in impulse_responses)
        for j in range(n):
            ej = eye[j]
            numer = sum((ei @ A @ sigma @ ej) ** 2 for A in impulse_responses)
            theta[i, j] = inv_sigma_diag[j] * numer / denom

    row_sums = theta.sum(axis=1, keepdims=True)
    theta_tilde = theta / row_sums
    return theta, theta_tilde


__all__ = ["generalized_vd"]
