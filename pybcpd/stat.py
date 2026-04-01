"""Statistical helper functions."""

from __future__ import annotations

import numpy as np


def mvmean(X: np.ndarray) -> np.ndarray:
    """Multivariate mean.  X has shape (N, D).  Returns (D,)."""
    return np.mean(X, axis=0)


def mvsdev(X: np.ndarray) -> np.ndarray:
    """Multivariate standard deviation (population).  X: (N, D) -> (D,).

    Clamped to a minimum of 1e-6.
    """
    sd = np.std(X, axis=0, ddof=0)
    return np.maximum(sd, 1e-6)


def lnddet(sdev: np.ndarray) -> float:
    """Log Gaussian determinant term (diagonal covariance).

    -0.5 * (D*log(2*pi) + 2*sum(log(sdev)))
    """
    D = len(sdev)
    return -0.5 * (D * np.log(2.0 * np.pi) + 2.0 * np.sum(np.log(sdev)))


def lnidet(sdev: float, D: int) -> float:
    """Log Gaussian determinant term (isotropic covariance)."""
    return -0.5 * D * (np.log(2.0 * np.pi) + 2.0 * np.log(sdev))


def lnnormd(x: np.ndarray, mu: np.ndarray, sdev: np.ndarray) -> float:
    """Log Gaussian density with diagonal covariance.

    -0.5 * sum(((x-mu)/sdev)^2) + lnddet(sdev)
    """
    z = (x - mu) / sdev
    return -0.5 * float(np.sum(z * z)) + lnddet(sdev)
