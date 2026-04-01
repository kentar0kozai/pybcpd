"""Geodesic kernel eigendecomposition.

Combines geodesic (graph-based) and Euclidean Gaussian kernels,
then performs Nyström eigendecomposition.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import dijkstra as sp_dijkstra

from .graph import SparseGraph
from .mt19937_64 import MT19937_64
from .sampling import downsample


def geokdecomp(
    Y: np.ndarray,
    graph: SparseGraph,
    K: int,
    beta: float,
    tau: float,
    eps: float = 1e-3,
    rng: MT19937_64 | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Geodesic kernel eigendecomposition.

    Parameters
    ----------
    Y : (M, D) source points
    graph : sparse graph on the source points
    K : initial number of Nyström samples
    beta : Gaussian bandwidth
    tau : mixing factor (0 = Euclidean only, 1 = geodesic only)
    eps : eigenvalue truncation threshold (relative)
    rng : optional random generator

    Returns
    -------
    Q : (M, K_new) eigenvectors
    L : (K_new,) eigenvalues
    K_new : number of retained eigenvalues
    """
    if rng is None:
        rng = MT19937_64()

    M, D = Y.shape
    a = tau
    c = K / M

    # sample subset via voxel-grid downsample (match C: e=-0.05)
    U = downsample(Y, K, e=-0.05, rng=rng)

    # geodesic distances from each sampled point
    geo_dists = sp_dijkstra(graph.adj, directed=False, indices=U)  # (K, M)

    # Gaussian on geodesic distances
    def _gaussd(d: np.ndarray, h: float) -> np.ndarray:
        return np.exp(-(d**2) / (2.0 * h * h))

    # Euclidean distances from each sampled point
    euc_dists = np.zeros((len(U), M))
    for j, u in enumerate(U):
        euc_dists[j] = np.linalg.norm(Y - Y[u], axis=1)

    # combined kernel: tau*gauss(geo) + (1-tau)*gauss(euc)
    # handle unreachable: C Dijkstra returns -1 (negative), scipy returns inf
    geo_kernel = np.where(np.isfinite(geo_dists), _gaussd(np.where(np.isfinite(geo_dists), geo_dists, 0.0), beta), 0.0)
    kerns = a * geo_kernel + (1 - a) * _gaussd(euc_dists, beta)  # (K, M)

    # K×K submatrix
    A = kerns[:, U]  # (K, K)

    # eigendecomposition
    eigvals, eigvecs = np.linalg.eigh(A)
    eigvals = eigvals[::-1]
    eigvecs = eigvecs[:, ::-1]

    # project to all M points
    Q_full = np.sqrt(c) * (kerns.T @ eigvecs) / eigvals[np.newaxis, :]
    L_full = eigvals / c

    # truncate by eps
    K_new = 1
    for k in range(1, K):
        if L_full[k] / L_full[0] > eps:
            K_new = k + 1
        else:
            break

    Q = Q_full[:, :K_new]
    L = L_full[:K_new]

    return Q, L, K_new
