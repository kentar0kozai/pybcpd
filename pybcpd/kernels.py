"""Kernel functions for point-set registration.

All functions accept arrays of shape (N, D) and (M, D) and return
an (N, M) kernel matrix via NumPy broadcasting.  Scalar (point-pair)
variants are also provided.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Distance helpers
# ---------------------------------------------------------------------------


def _sq_distances(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances between rows of X (N,D) and Y (M,D).

    Returns an (N, M) matrix.
    """
    X2 = np.sum(X**2, axis=1, keepdims=True)  # (N, 1)
    Y2 = np.sum(Y**2, axis=1, keepdims=True)  # (M, 1)
    return np.maximum(X2 + Y2.T - 2.0 * X @ Y.T, 0.0)


def _l1_distances(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """L1 (Manhattan) distances between rows of X (N,D) and Y (M,D)."""
    return np.sum(np.abs(X[:, np.newaxis, :] - Y[np.newaxis, :, :]), axis=2)


# ---------------------------------------------------------------------------
# Kernel matrices  (N, D) x (M, D)  -> (N, M)
# ---------------------------------------------------------------------------


def gauss(X: np.ndarray, Y: np.ndarray, h: float = 1.0) -> np.ndarray:
    """Gaussian RBF kernel: exp(-||x-y||^2 / (2*h^2))."""
    return np.exp(-_sq_distances(X, Y) / (2.0 * h * h))


def sgauss(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Standard Gaussian (h=1): exp(-||x-y||^2 / 2)."""
    return gauss(X, Y, h=1.0)


def laplace(X: np.ndarray, Y: np.ndarray, h: float = 1.0) -> np.ndarray:
    """Laplacian kernel: exp(-||x-y||_1 / h)."""
    return np.exp(-_l1_distances(X, Y) / h)


def imquad(X: np.ndarray, Y: np.ndarray, h: float = 1.0) -> np.ndarray:
    """Inverse multiquadric kernel: 1/sqrt(h^2 + ||x-y||^2)."""
    return 1.0 / np.sqrt(h * h + _sq_distances(X, Y))


def rational(X: np.ndarray, Y: np.ndarray, h: float = 1.0) -> np.ndarray:
    """Rational quadratic kernel: 1 - d^2/(d^2 + h^2)."""
    d2 = _sq_distances(X, Y)
    return 1.0 - d2 / (d2 + h * h)


def anigauss(X: np.ndarray, Y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Anisotropic Gaussian with per-dimension widths *w* (shape (D,)).

    exp(-sum_d ((x_d - y_d)/w_d)^2 / 2)
    """
    Xs = X / w[np.newaxis, :]
    Ys = Y / w[np.newaxis, :]
    return np.exp(-_sq_distances(Xs, Ys) / 2.0)


# ---------------------------------------------------------------------------
# Point-pair scalar kernels (for single-pair evaluation)
# ---------------------------------------------------------------------------


def gauss_scalar(x: np.ndarray, y: np.ndarray, h: float = 1.0) -> float:
    """Gaussian kernel between two 1-D vectors."""
    d2 = float(np.sum((x - y) ** 2))
    return float(np.exp(-d2 / (2.0 * h * h)))


def laplace_scalar(x: np.ndarray, y: np.ndarray, h: float = 1.0) -> float:
    d1 = float(np.sum(np.abs(x - y)))
    return float(np.exp(-d1 / h))


def imquad_scalar(x: np.ndarray, y: np.ndarray, h: float = 1.0) -> float:
    d2 = float(np.sum((x - y) ** 2))
    return 1.0 / np.sqrt(h * h + d2)


def rational_scalar(x: np.ndarray, y: np.ndarray, h: float = 1.0) -> float:
    d2 = float(np.sum((x - y) ** 2))
    return 1.0 - d2 / (d2 + h * h)


# ---------------------------------------------------------------------------
# Kernel selector  (0=gauss, 1=imquad, 2=rational, 3=laplace)
# ---------------------------------------------------------------------------

KERNEL_FUNCS = {
    0: gauss,
    1: imquad,
    2: rational,
    3: laplace,
}

KERNEL_SCALAR_FUNCS = {
    0: gauss_scalar,
    1: imquad_scalar,
    2: rational_scalar,
    3: laplace_scalar,
}


def kernel_matrix(X: np.ndarray, Y: np.ndarray, kind: int, h: float) -> np.ndarray:
    """Build the (N, M) kernel matrix for kernel type *kind*."""
    return KERNEL_FUNCS[kind](X, Y, h)


def kernel_scalar(x: np.ndarray, y: np.ndarray, kind: int, h: float) -> float:
    """Evaluate a single kernel entry k(x, y)."""
    return KERNEL_SCALAR_FUNCS[kind](x, y, h)
