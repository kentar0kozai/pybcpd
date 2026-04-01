"""Gram matrix eigendecomposition via Nyström approximation."""

from __future__ import annotations

from typing import Callable

import numpy as np

from . import kernels as K
from .mt19937_64 import MT19937_64


def gramdecomp(
    Y: np.ndarray,
    n_components: int,
    beta: float,
    kernel_fn: Callable[[np.ndarray, np.ndarray, float], np.ndarray] | None = None,
    rng: MT19937_64 | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Nyström approximation of the Gram (kernel) matrix.

    Parameters
    ----------
    Y : (M, D) source point set.
    n_components : K — number of Nyström samples / eigenvectors.
    beta : kernel bandwidth parameter.
    kernel_fn : callable(X1, X2, h) -> (N1, N2) matrix.
                Defaults to Gaussian kernel.
    rng : random generator.

    Returns
    -------
    Q : (M, K) eigenvectors.
    L : (K,) eigenvalues (regularised with +1e-9).
    """
    if rng is None:
        rng = MT19937_64()
    if kernel_fn is None:
        kernel_fn = K.gauss

    M = Y.shape[0]
    k = min(n_components, M)
    c = k / M

    # random subset
    U = rng.permutation(M)[:k]
    Yu = Y[U]

    # K×K kernel matrix on subset
    A = kernel_fn(Yu, Yu, beta)  # (K, K)

    # symmetric eigendecomposition (ascending order)
    eigvals, eigvecs = np.linalg.eigh(A)  # eigvals ascending

    # reverse to descending order
    eigvals = eigvals[::-1]
    eigvecs = eigvecs[:, ::-1]  # columns reversed

    # project all M points: Q[m, k] = sqrt(c) * sum_i eigvecs[i,k]*kernel(Y[m], Yu[i]) / eigvals[k]
    Kmu = kernel_fn(Y, Yu, beta)  # (M, K)
    Q = np.sqrt(c) * (Kmu @ eigvecs) / eigvals[np.newaxis, :]

    # eigenvalues
    L = eigvals / c + 1e-9

    return Q, L
