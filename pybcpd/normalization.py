"""Normalization and denormalization of point sets.

All point arrays have shape ``(N, D)``.
"""

from __future__ import annotations

import numpy as np


def _mean(X: np.ndarray) -> np.ndarray:
    """Mean of each dimension. X: (N, D) -> (D,)."""
    return np.mean(X, axis=0)


def _scale(X: np.ndarray, mu: np.ndarray) -> float:
    """RMS deviation of X from mu (scalar)."""
    N, D = X.shape
    return float(np.sqrt(np.sum((X - mu) ** 2) / (N * D)))


def normalize(X: np.ndarray, mu: np.ndarray, sc: float) -> np.ndarray:
    """Normalize: X_new = (X - mu) / sc."""
    return (X - mu) / sc


def denormalize(X: np.ndarray, mu: np.ndarray, sc: float) -> np.ndarray:
    """Denormalize: X_new = X * sc + mu."""
    return X * sc + mu


def normalizer(
    X: np.ndarray,
    Y: np.ndarray,
    ntype: str = "e",
) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Compute normalization statistics for target *X* and source *Y*.

    Parameters
    ----------
    X : (N, D) target point set
    Y : (M, D) source point set
    ntype : str
        ``'e'`` — independent normalization (default),
        ``'x'`` — both use X's statistics,
        ``'y'`` — both use Y's statistics,
        ``'n'`` — skip normalization (scale = 1, mu = 0).

    Returns
    -------
    muX, scX, muY, scY
    """
    D = X.shape[1]

    if ntype == "n":
        zeros = np.zeros(D)
        return zeros.copy(), 1.0, zeros.copy(), 1.0

    assert ntype in ("e", "x", "y"), f"Unknown normalization type: {ntype!r}"

    muX = _mean(X)
    scX = _scale(X, muX)
    muY = _mean(Y)
    scY = _scale(Y, muY)

    if ntype == "x":
        muY = muX.copy()
        scY = scX
    elif ntype == "y":
        muX = muY.copy()
        scX = scY

    return muX, scX, muY, scY
