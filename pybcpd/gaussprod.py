"""Gaussian product computation for the E-step.

Computes  w, PX, Pfx  using direct / neighbour-truncated / Nyström modes.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .kdtree import KDTree
from .kernels import _sq_distances, anigauss, gauss


def gaussprod(
    Y: np.ndarray,
    X: np.ndarray,
    q: np.ndarray,
    h: float,
    fy: np.ndarray | None = None,
    fx: np.ndarray | None = None,
    hf: np.ndarray | None = None,
    nystrom_indices: np.ndarray | None = None,
    tree: KDTree | None = None,
    dlt: float = 5.0,
    lim: float = 1e6,
    transpose: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Compute the Gaussian-product quantities for the BCPD E-step.

    In the standard (non-transpose) mode this computes, for each
    source point m:

        w[m]   = sum_n  q[n] * k(Y[m], X[n])
        PX[m]  = sum_n  q[n] * k(Y[m], X[n]) * X[n]
        Pfx[m] = sum_n  q[n] * k(Y[m], X[n]) * fx[n]

    In **transpose** mode (for outlier probability), it computes
    only the scalar weight vector for each target point.

    Parameters
    ----------
    Y : (M, D) source points
    X : (N, D) target points
    q : (N,) or (M,) weight vector
    h : Gaussian kernel bandwidth
    fy, fx : (M, Df), (N, Df) optional function values
    hf : (Df,) per-dimension function widths
    nystrom_indices : (P,) indices into [0..M+N) for Nyström approx
    tree : pre-built KDTree on the *query* side (X or Y)
    dlt : neighbour width multiplier for truncated mode
    lim : maximum radius cap
    transpose : if True, swap roles of X and Y

    Returns
    -------
    w  : (I,) weight vector (I = M or N depending on transpose)
    PX : (I, D) or None   (None when transpose=True)
    Pfx: (I, Df) or None  (None when transpose=True or no fx/fy)
    """
    M, D = Y.shape
    N = X.shape[0]
    Df = fx.shape[1] if fx is not None and fx.ndim == 2 else 0

    if transpose:
        A, B, F, G = X, Y, fx, fy
        I, J = N, M
    else:
        A, B, F, G = Y, X, fy, fx
        I, J = M, N

    # -- Truncated (local) via KD-tree --------------------------------------
    if tree is not None:
        return _local(A, B, q, h, F, G, hf, tree, I, J, D, Df, dlt, lim, transpose)

    # -- Nyström approximation -----------------------------------------------
    P = len(nystrom_indices) if nystrom_indices is not None else 0
    if P > 0:
        return _nystrom(A, B, q, h, F, G, hf, nystrom_indices, I, J, D, Df, M, Y, X, fy, fx, transpose)

    # -- Direct computation --------------------------------------------------
    return _direct(A, B, q, h, F, G, hf, I, J, D, Df, transpose)


def _direct(A, B, q, h, F, G, hf, I, J, D, Df, tr):
    Kab = gauss(A, B, h)  # (I, J)
    if hf is not None and F is not None and G is not None:
        Kab = Kab * anigauss(F, G, hf)
    Kq = Kab * q[np.newaxis, :]  # (I, J)
    w = Kq.sum(axis=1)
    if tr:
        return w, None, None
    PX = Kq @ B  # (I, D)
    Pfx = Kq @ G if Df else None  # (I, Df)
    return w, PX, Pfx


def _local(A, B, q, h, F, G, hf, tree, I, J, D, Df, dlt, lim, tr):
    rad = min(h * dlt, lim)
    w = np.zeros(I)
    PX = None if tr else np.zeros((I, D))
    Pfx = None if (tr or Df == 0) else np.zeros((I, Df))

    for i in range(I):
        ids = tree.eballsearch(A[i], rad)
        if len(ids) == 0:
            continue
        d2 = np.sum((A[i] - B[ids]) ** 2, axis=1)
        kv = np.exp(-d2 / (2.0 * h * h))
        if hf is not None and F is not None and G is not None:
            diff_f = (F[i] - G[ids]) / hf
            kv *= np.exp(-0.5 * np.sum(diff_f**2, axis=1))
        qk = q[ids] * kv
        w[i] = qk.sum()
        if not tr:
            PX[i] = qk @ B[ids]
            if Pfx is not None:
                Pfx[i] = qk @ G[ids]

    return w, PX, Pfx


def _nystrom(A, B, q, h, F, G, hf, nystrom_indices, I, J, D, Df, M, Y, X, fy, fx, tr):
    P = len(nystrom_indices)
    # build subset Z, W
    Z = np.empty((P, D))
    W_f = np.empty((P, Df)) if Df else None
    for p, k in enumerate(nystrom_indices):
        if k < M:
            Z[p] = Y[k]
            if Df and fy is not None:
                W_f[p] = fy[k]
        else:
            Z[p] = X[k - M]
            if Df and fx is not None:
                W_f[p] = fx[k - M]

    def _kern(P1, P2, Fv1=None, Fv2=None):
        k = gauss(P1, P2, h)
        if hf is not None and Fv1 is not None and Fv2 is not None:
            k = k * anigauss(Fv1, Fv2, hf)
        return k

    # E = K(Z, B) @ diag(q) — aggregate
    KZB = _kern(Z, B, W_f, G)  # (P, J)
    E_w = (KZB * q[np.newaxis, :]).sum(axis=1)  # (P,)
    if not tr:
        E_PX = (KZB * q[np.newaxis, :]) @ B  # (P, D)
        E_Pfx = ((KZB * q[np.newaxis, :]) @ G) if Df else None
        E = np.column_stack([E_w, E_PX] + ([E_Pfx] if E_Pfx is not None else []))
    else:
        E = E_w[:, np.newaxis]

    nc = E.shape[1]

    # KZZ
    KZZ = _kern(Z, Z, W_f, W_f) + 1e-6 * np.eye(P)
    # solve KZZ \ E
    cf = cho_factor(KZZ)
    coeff = cho_solve(cf, E)  # (P, nc)

    # K(A, Z) @ coeff
    KAZ = _kern(A, Z, F, W_f)  # (I, P)
    result = KAZ @ coeff  # (I, nc)

    w = result[:, 0]
    if tr:
        return w, None, None
    PX = result[:, 1 : 1 + D]
    Pfx = result[:, 1 + D :] if Df else None
    return w, PX, Pfx
