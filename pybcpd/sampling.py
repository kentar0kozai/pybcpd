"""Point-cloud downsampling strategies.

Provides random, inverse-density, voxel-grid, and variance-aware
downsampling methods.
"""

from __future__ import annotations

import numpy as np

from .kdtree import KDTree
from .mt19937_64 import MT19937_64


def _resampling(probs: np.ndarray, L: int, rng) -> np.ndarray:
    """Systematic resampling.  Returns counts array of length N.

    Uses closed-interval [0, 1] random draws.
    """
    N = len(probs)
    counts = np.zeros(N, dtype=np.intp)
    cum = np.cumsum(probs)
    u = rng.random_closed() / L
    i = 0
    for j in range(L):
        while u > cum[i] and i < N - 1:
            i += 1
        counts[i] += 1
        u = (j + 1 + rng.random_closed()) / L
    return counts


def _counts_to_indices(counts: np.ndarray, L: int) -> np.ndarray:
    """Expand a counts vector to a flat index array of length L."""
    indices = np.repeat(np.arange(len(counts)), counts)
    return indices[:L]


# ---- Method A: random downsample ------------------------------------------


def downsample_random(N: int, L: int, rng: np.random.Generator) -> np.ndarray:
    """Return a random permutation of indices (first *L* used)."""
    perm = rng.permutation(N)
    return perm[:L]


# ---- Method B: inverse-density downsample ---------------------------------


def downsample_density(X: np.ndarray, L: int, e: float, rng: np.random.Generator) -> np.ndarray:
    """Downsample proportional to inverse neighbour density.

    Parameters
    ----------
    X : (N, D) point set
    L : target number of samples
    e : ball radius for neighbour counting
    """
    N = X.shape[0]
    tree = KDTree(X)
    w = np.zeros(N)
    for n in range(N):
        ids = tree.eballsearch(X[n], e)
        w[n] = 1.0 / max(len(ids), 1)
    w /= w.sum()
    counts = _resampling(w, L, rng)
    return _counts_to_indices(counts, L)


# ---- Method C: voxel-grid downsample --------------------------------------


def _voxelize(X: np.ndarray, e: float):
    """Assign each point to a voxel index.  Returns (voxel_ids, K)."""
    N, D = X.shape
    mins = X.min(axis=0)
    maxs = X.max(axis=0)
    divs = np.maximum(np.ceil((maxs - mins) / e).astype(int), 1)
    cum = np.ones(D, dtype=np.int64)
    for d in range(1, D):
        cum[d] = cum[d - 1] * divs[d - 1]

    coords = np.floor((X - mins) / e).astype(int)
    coords = np.clip(coords, 0, divs - 1)
    vids = (coords * cum).sum(axis=1)
    K = int(cum[-1] * divs[-1])
    return vids, K, divs, cum


def downsample_voxel(X: np.ndarray, L: int, e: float, rng: np.random.Generator) -> np.ndarray:
    """Downsample using voxel-grid filtering (uniform within each voxel)."""
    N = X.shape[0]
    vids, K, _, _ = _voxelize(X, e)
    if K >= 1e8:
        raise ValueError("Voxel grid width is too small.")
    np_counts = np.bincount(vids, minlength=K)
    w = np.zeros(N)
    for n in range(N):
        w[n] = 1.0 / np_counts[vids[n]]
    w /= w.sum()
    counts = _resampling(w, L, rng)
    return _counts_to_indices(counts, L)


# ---- VGI sample (variance-aware) ------------------------------------------


def vgisample(
    X: np.ndarray,
    L: int,
    fx: np.ndarray,
    e: float,
    eps: float,
    lmd: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Voxel-grid importance sampling with feature-variance weighting.

    Parameters
    ----------
    X : (N, D) point positions
    L : target sample count
    fx : (N, Df) function values
    e : voxel width (negative means use max-variance mode)
    eps : floor weight
    lmd : geometry weight factor
    """
    flag = e < 0
    e = abs(e)
    assert e > 0

    N, D = X.shape
    Df = fx.shape[1] if fx.ndim > 1 else 1
    if fx.ndim == 1:
        fx = fx[:, np.newaxis]

    vids, K, divs, cum = _voxelize(X, e)
    if K >= 1e8:
        raise ValueError("Voxel grid width is too small.")
    np_counts = np.bincount(vids, minlength=K)

    max_var = np.zeros(N)
    sum_var = np.zeros(N)

    for d in range(Df):
        ave = np.zeros(K)
        np.add.at(ave, vids, fx[:, d])
        nz = np_counts > 0
        ave[nz] /= np_counts[nz]

        var = np.zeros(K)
        np.add.at(var, vids, (fx[:, d] - ave[vids]) ** 2)
        var[nz] /= np_counts[nz]

        v_per_point = var[vids]
        max_var = np.maximum(max_var, v_per_point)
        sum_var += v_per_point

    if flag:
        wf = np.sqrt(max_var)
    else:
        wf = np.sqrt(sum_var)

    # geometry term
    wg = np.zeros(K)
    if lmd > 0:
        for k in range(K):
            if np_counts[k] == 0:
                continue
            empty = 0
            for d in range(D):
                coord = (k // cum[d]) % divs[d]
                if coord == 0:
                    empty += 1
                elif np_counts[k - cum[d]] == 0:
                    empty += 1
                if coord == divs[d] - 1:
                    empty += 1
                elif np_counts[k + cum[d]] == 0:
                    empty += 1
            wg[k] = 0.0 if empty == 2 * D else empty / (2.0 * D)

    w = np.maximum(wf, lmd * wg[vids]) + eps
    w /= w.sum()

    counts = _resampling(w, L, rng)
    return _counts_to_indices(counts, L)


# ---- Unified interface ----------------------------------------------------


def downsample(
    X: np.ndarray,
    L: int,
    e: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Downsample *X* (N, D) to *L* points.

    Parameters
    ----------
    e : float
        ``e > 0`` — inverse-density mode (radius *e*),
        ``e < 0`` — voxel-grid mode (width ``-e``),
        ``e == 0``— pure random.
    rng : numpy random Generator (created if None).

    Returns
    -------
    indices : 1-D int array of length *L*
    """
    if rng is None:
        rng = MT19937_64()
    N = X.shape[0]
    if L >= N:
        return np.arange(N)
    if e < 0:
        return downsample_voxel(X, L, -e, rng)
    elif e > 0:
        return downsample_density(X, L, e, rng)
    else:
        return downsample_random(N, L, rng)
