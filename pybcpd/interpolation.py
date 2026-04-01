"""Interpolation routines for recovering full-resolution results."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve

from .bcpd import _decode_lowrank, _encode_lowrank, _invert_transform
from .gramdecomp import gramdecomp
from .kdtree import KDTree
from .kernels import KERNEL_FUNCS, gauss, kernel_matrix
from .mt19937_64 import MT19937_64


def interpolate1(
    Y_full: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    s: float,
    R: np.ndarray,
    t: np.ndarray,
    r: float,
    D: int,
    M: int,
    K: int,
    bet: float,
    lmd: float,
    kernel_type: int,
    opt: int,
    rng: MT19937_64 | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate to original resolution (standard kernels).

    Parameters
    ----------
    Y_full : (N_full, D) original source points
    x, y   : (M, D) results from downsampled registration
    w      : (M,) match weights
    s, R, t, r : transformation parameters
    D, M, K, bet, lmd : dimensions and kernel parameters
    kernel_type : 0-3
    opt : option flags

    Returns
    -------
    T : (N_full, D) transformed shape
    V : (N_full, D) displacement field
    """
    from .info import OPT_AFFIN, OPT_NONRG

    if rng is None:
        rng = MT19937_64()

    N_full = Y_full.shape[0]
    affine = bool(opt & OPT_AFFIN)
    nonrigid_only = bool(opt & OPT_NONRG)
    kernel_fn = KERNEL_FUNCS[kernel_type]

    u = np.zeros((N_full, D))
    V = np.zeros((N_full, D))

    if lmd >= 1e8 or nonrigid_only:
        u = Y_full.copy()
    else:
        cc = lmd * (r / s) ** 2
        ix = _invert_transform(x, s, R, t, affine=affine)
        W_coeff = ix - y  # (M, D) initial E

        if K > 0:
            # Nyström approach
            Q, L = gramdecomp(y, K, bet, kernel_fn=kernel_fn, rng=rng)

            # A[i,j] = sum_m w[m]*Q[m,i]*Q[m,j] + delta(i,j)*cc/L[i]
            wQ = w[:, np.newaxis] * Q  # (M, K)
            A = Q.T @ wQ  # (K, K)
            A[np.arange(K), np.arange(K)] += cc / L

            # B = Q^T @ (w * E)
            wE = w[:, np.newaxis] * W_coeff
            B = Q.T @ wE  # (K, D)

            cf = cho_factor(A)
            B = cho_solve(cf, B)

            # W = (w*E - wQ @ B) / cc
            W_coeff = (wE - wQ @ B) / cc

            # Interpolate to full resolution via a new Nyström
            U_idx = rng.permutation(N_full)[:K]
            Yu = Y_full[U_idx]  # (K, D)
            A2 = kernel_fn(Yu, Yu, bet) + 1e-6 * np.eye(K)

            # B2[k, d] = sum_m kernel(Yu[k], y[m]) * W[m, d]
            Kuy = kernel_fn(Yu, y, bet)  # (K, M)
            B2 = Kuy @ W_coeff
            cf2 = cho_factor(A2)
            B2 = cho_solve(cf2, B2)

            # V[n, d] = sum_k kernel(Y_full[n], Yu[k]) * B2[k, d]
            Kfu = kernel_fn(Y_full, Yu, bet)  # (N_full, K)
            V = Kfu @ B2
            u = Y_full + V

        else:
            # Direct approach
            G = kernel_fn(y, y, bet)  # (M, M)
            G[np.arange(M), np.arange(M)] += cc / w

            cf = cho_factor(G)
            W_coeff = cho_solve(cf, W_coeff)

            # V[n, d] = sum_m kernel(Y_full[n], y[m]) * W[m, d]
            Kfy = kernel_fn(Y_full, y, bet)  # (N_full, M)
            V = Kfy @ W_coeff
            u = Y_full + V

    # T = s * R @ u + t
    T = (u @ R.T) * s + t

    return T, V


def interpolate2(
    Y_full: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    s: float,
    R: np.ndarray,
    t: np.ndarray,
    r: float,
    LQ: tuple[np.ndarray, np.ndarray],
    U_indices: np.ndarray,
    D: int,
    M: int,
    K: int,
    lmd: float,
    opt: int,
    ssm: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate to original resolution (geodesic / SSM kernel).

    Parameters
    ----------
    LQ : (L, Q) where L is (K,) eigenvalues, Q is (N_full, K) eigenvectors
    U_indices : index mapping from downsampled to full
    """
    from .info import OPT_AFFIN, OPT_NONRG

    N_full = Y_full.shape[0]
    affine = bool(opt & OPT_AFFIN)
    nonrigid_only = bool(opt & OPT_NONRG)

    L, Q_full = LQ

    # Build Qy: the Q matrix restricted to the downsampled indices
    if ssm:
        Qy = np.zeros((M * D, K))
        for k in range(K):
            for m in range(M):
                for d in range(D):
                    Qy[d + D * m, k] = Q_full[d + D * U_indices[m], k]
    else:
        Qy = Q_full[U_indices[:M]]  # (M, K)

    u = np.zeros((N_full, D))
    V = np.zeros((N_full, D))

    if lmd >= 1e8 or nonrigid_only:
        u = Y_full.copy()
    else:
        ix = _invert_transform(x, s, R, t, affine=affine)
        E = ix - y  # (M, D)
        B = _encode_lowrank(E, w, s, r, L, Qy, lmd, ssm=ssm)
        u, V = _decode_lowrank(Y_full, Q_full, B, ssm=ssm)

    T = (u @ R.T) * s + t
    return T, V


def interpolate_x(
    y: np.ndarray,
    X: np.ndarray,
    r: float,
    K_nn: int = 30,
) -> np.ndarray:
    """Interpolate target correspondence via k-NN weighted average.

    Parameters
    ----------
    y : (M, D) deformed source
    X : (N, D) original target
    r : Gaussian width
    K_nn : number of neighbours (default 30)

    Returns
    -------
    x : (M, D) interpolated target
    """
    M, D = y.shape
    N = X.shape[0]
    K_nn = min(K_nn, N)

    tree = KDTree(X)
    x = np.zeros((M, D))

    for m in range(M):
        dists, idxs = tree._tree.query(y[m], k=K_nn, distance_upper_bound=2.0 * r)
        idxs = np.atleast_1d(idxs)
        dists = np.atleast_1d(dists)
        mask = np.isfinite(dists) & (idxs < N)

        if mask.sum() == 0:
            # fall back to nearest neighbour
            nn_idx, _ = tree.nnsearch(y[m])
            x[m] = X[nn_idx]
        else:
            valid_idx = idxs[mask]
            d2 = np.sum((y[m] - X[valid_idx]) ** 2, axis=1)
            wts = np.exp(-d2 / (2.0 * r * r))
            total = wts.sum()
            if total < 1e-300:
                x[m] = X[valid_idx[0]]
            else:
                x[m] = (wts[:, np.newaxis] * X[valid_idx]).sum(axis=0) / total

    return x
