"""Sparse graph construction and shortest-path computation.

Uses ``scipy.sparse`` for graph storage and ``scipy.sparse.csgraph``
for Dijkstra shortest paths.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.csgraph import dijkstra as sp_dijkstra

from .kdtree import KDTree


class SparseGraph:
    """Sparse weighted undirected graph."""

    def __init__(self, adj):
        """Wrap an existing CSR adjacency matrix."""
        self.adj = adj
        self.N = adj.shape[0]

    # -- construction helpers ------------------------------------------------

    @staticmethod
    def from_points(Y: np.ndarray, K: int, emax: float = np.inf) -> "SparseGraph":
        """Build a symmetric K-NN graph from a point set *Y* (M, D)."""
        M, D = Y.shape
        tree = KDTree(Y)
        adj = lil_matrix((M, M), dtype=np.float64)

        for v in range(M):
            idxs = tree.knnsearch(Y[v], K, emax=emax, exclude=v)
            for u in idxs:
                u = int(u)
                w = float(np.linalg.norm(Y[v] - Y[u]))
                adj[v, u] = w
                adj[u, v] = w

        return SparseGraph(adj.tocsr())

    @staticmethod
    def from_mesh(Y: np.ndarray, mesh_file: str | Path) -> "SparseGraph":
        """Build a graph from a mesh/edge file.

        The file contains rows with 2 (edges) or 3 (triangles) integer indices.
        """
        M, D = Y.shape
        data = np.loadtxt(mesh_file, dtype=np.float64)
        lines = np.round(data).astype(int)
        if lines.ndim == 1:
            lines = lines.reshape(1, -1)
        nc = lines.shape[1]
        if nc not in (2, 3):
            raise ValueError("Edge/face definition file must contain 2 or 3 columns.")

        idx_min = lines.min()
        if idx_min not in (0, 1):
            raise ValueError("The minimum node index must be 0 or 1.")
        offset = 1 if idx_min >= 1 else 0

        adj = lil_matrix((M, M), dtype=np.float64)

        def _add(u: int, v: int) -> None:
            w = float(np.linalg.norm(Y[u] - Y[v]))
            adj[u, v] = w
            adj[v, u] = w

        for row in lines:
            v0 = int(row[0]) - offset
            v1 = int(row[1]) - offset
            _add(v0, v1)
            if nc == 3:
                v2 = int(row[2]) - offset
                _add(v1, v2)
                _add(v2, v0)

        return SparseGraph(adj.tocsr())

    # -- shortest paths ------------------------------------------------------

    def dijkstra(
        self,
        sources: np.ndarray | int | None = None,
    ) -> np.ndarray:
        """Compute shortest-path distance matrix.

        Parameters
        ----------
        sources : int, array of ints, or None (all-pairs)

        Returns
        -------
        dist_matrix : np.ndarray
        """
        indices = sources
        return sp_dijkstra(self.adj, directed=False, indices=indices)
