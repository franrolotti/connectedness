"""Generalized forecast-error variance decomposition (Koop-Pesaran-Shin)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def ma_coefficients(
    var_coefs: NDArray[np.float64] | Sequence[NDArray[np.float64]],
    horizon: int,
) -> list[NDArray[np.float64]]:
    r"""Moving-average coefficients of a VAR(p) up to ``horizon - 1``.

    Uses the recursion :math:`\Psi_0 = I` and
    :math:`\Psi_h = \sum_{j=1}^{\min(h, p)} A_j \Psi_{h-j}`.

    Parameters
    ----------
    var_coefs
        Lag matrices ``A_1, ..., A_p``, array of shape ``(p, N, N)`` or a
        sequence of ``(N, N)`` matrices.
    horizon
        Forecast horizon ``H >= 1``. Returns ``Psi_0, ..., Psi_{H-1}``.

    Returns
    -------
    list of np.ndarray
        ``H`` matrices of shape ``(N, N)``.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    a = np.asarray(var_coefs, dtype=np.float64)
    if a.ndim != 3 or a.shape[1] != a.shape[2]:
        raise ValueError(f"var_coefs must have shape (p, N, N), got {a.shape}")
    p, n, _ = a.shape
    psi: list[NDArray[np.float64]] = [np.eye(n)]
    for h in range(1, horizon):
        acc = np.zeros((n, n), dtype=np.float64)
        for j in range(1, min(h, p) + 1):
            acc += a[j - 1] @ psi[h - j]
        psi.append(acc)
    return psi


def generalized_vd(
    impulse_responses: Sequence[NDArray[np.float64]],
    sigma: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    r"""Compute the generalized variance decomposition.

    Implements the Koop-Pesaran-Shin (KPS) generalized FEVD used by
    Diebold and Yilmaz (2012):

    .. math::
        \theta_{ij}^H = \frac{\sigma_{jj}^{-1} \sum_{h=0}^{H-1}
            (e_i^\top \Psi_h \Sigma e_j)^2}
            {\sum_{h=0}^{H-1} e_i^\top \Psi_h \Sigma \Psi_h^\top e_i}.

    Parameters
    ----------
    impulse_responses
        Moving-average coefficient matrices ``Psi_0, ..., Psi_{H-1}``, each
        ``(N, N)``; the length of the sequence is the forecast horizon ``H``.
        Use :func:`ma_coefficients` to build them from VAR lag matrices.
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
    psi = np.asarray(impulse_responses, dtype=np.float64)
    if psi.ndim != 3 or psi.shape[1:] != (n, n):
        raise ValueError(
            f"impulse_responses must be a sequence of ({n}, {n}) matrices, got {psi.shape}"
        )

    psi_sigma = psi @ sigma  # (H, N, N)
    numer = (psi_sigma**2).sum(axis=0)  # [i, j] = sum_h (e_i' Psi_h Sigma e_j)^2
    denom = np.einsum("hij,hij->i", psi_sigma, psi)  # diag of sum_h Psi_h Sigma Psi_h'
    theta = numer / denom[:, None] / np.diag(sigma)[None, :]

    theta_tilde = theta / theta.sum(axis=1, keepdims=True)
    return theta, theta_tilde


__all__ = ["generalized_vd", "ma_coefficients"]
