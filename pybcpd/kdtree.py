"""KD-tree wrapper using scipy.spatial.cKDTree.

Provides nearest-neighbour, k-NN, and ball search operations
using SciPy's optimised implementation.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


class KDTree:
    """Thin wrapper around ``cKDTree``."""

    def __init__(self, X: np.ndarray):
        """Build a KD-tree from points *X* of shape ``(N, D)``."""
        self._tree = cKDTree(X)
        self._X = X

    @property
    def data(self) -> np.ndarray:
        return self._X

    # -- nearest neighbour ---------------------------------------------------

    def nnsearch(self, y: np.ndarray) -> tuple[int, float]:
        """Return ``(index, distance)`` for the nearest neighbour of *y*."""
        dist, idx = self._tree.query(y, k=1)
        return int(idx), float(dist)

    # -- k-nearest neighbours ------------------------------------------------

    def knnsearch(
        self,
        y: np.ndarray,
        K: int,
        emax: float = np.inf,
        exclude: int = -1,
    ) -> np.ndarray:
        """Return indices of up to *K* nearest neighbours.

        Parameters
        ----------
        y : (D,) query point
        K : number of neighbours
        emax : maximum distance
        exclude : index to exclude (the point itself) or -1

        Returns
        -------
        indices : 1-D int array of neighbour indices (length <= K)
        """
        # query K+1 to allow excluding self
        k = K + 1 if exclude >= 0 else K
        dists, idxs = self._tree.query(y, k=k, distance_upper_bound=emax)
        idxs = np.atleast_1d(idxs)
        dists = np.atleast_1d(dists)
        # filter infinities (returned by cKDTree when fewer than k found)
        mask = np.isfinite(dists)
        if exclude >= 0:
            mask &= idxs != exclude
        return idxs[mask][:K]

    # -- epsilon-ball search -------------------------------------------------

    def eballsearch(self, y: np.ndarray, e: float) -> np.ndarray:
        """Return indices of all points within distance *e* of *y*."""
        return np.asarray(self._tree.query_ball_point(y, e), dtype=np.intp)

    # -- batched queries -----------------------------------------------------

    def query_ball_matrix(self, Y: np.ndarray, e: float) -> list[np.ndarray]:
        """For each row of *Y* (M, D), return ball-search results."""
        return [np.asarray(ids, dtype=np.intp) for ids in self._tree.query_ball_point(Y, e)]

    def knn_batch(self, Y: np.ndarray, K: int, emax: float = np.inf) -> tuple[np.ndarray, np.ndarray]:
        """Batch k-NN query. Returns ``(distances, indices)``."""
        return self._tree.query(Y, k=K, distance_upper_bound=emax)
