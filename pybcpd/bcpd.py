"""Core variational Bayes registration loop.

All point arrays use shape ``(N, D)`` (row = point).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve, lu_factor, lu_solve, solve
from scipy.special import digamma as _digamma

from .gaussprod import gaussprod
from .gramdecomp import gramdecomp
from .info import (
    COV_LQ,
    FUNC_X,
    FUNC_Y,
    OPT_AFFIN,
    OPT_DBIAS,
    OPT_HISTO,
    OPT_ISOVF,
    OPT_LOCAL,
    OPT_NONRG,
    OPT_NOSCL,
    OPT_NOSIM,
    OPT_PATHX,
    OPT_PATHY,
    OPT_PFLOG,
    OPT_QUIET,
    OPT_SAVEX,
    OPT_SAVEY,
    SOURCE,
    TARGET,
    ZERO,
)
from .kdtree import KDTree
from .kernels import KERNEL_FUNCS, anigauss, gauss, kernel_matrix
from .mt19937_64 import MT19937_64
from .stat import lnddet, lnidet, lnnormd, mvmean, mvsdev

# ---------------------------------------------------------------------------
# Data-classes mirroring C structs  pwsz / pwpm
# ---------------------------------------------------------------------------


@dataclass
class ProblemSize:
    D: int = 0  # dimensionality
    Df: int = 0  # co-domain dimension (DET)
    M: int = 0  # #source points
    N: int = 0  # #target points
    K: int = 0  # rank for G (low-rank / geodesic)
    J: int = 0  # rank for P (Nyström)


@dataclass
class Params:
    fn: list[str] = field(default_factory=lambda: [""] * 8)
    nrm: str = "e"
    nrf: str = "e"
    opt: int = 0
    nlp: int = 500
    llp: int = 0
    G: int = 0
    J: int = 0
    K: int = 0
    dlt: float = 5.0
    omg: float = 0.0
    gma: float = 1.0
    fpv: float = 0.0
    lim: float = 1e6
    lmd: float = 2.0
    bet: float = 2.0
    eta: float = 0.0
    rns: int = 0
    btn: float = 1e100
    kpa: float = 0.0
    cnv: float = 1e-4
    vep: float = -1.0
    vlm: float = 0.0
    dwn: list[int] = field(default_factory=lambda: [0, 0])
    dwr: list[float] = field(default_factory=lambda: [0.0, 0.0])
    nnk: int = 0
    nnr: float = 0.0
    tau: float = 0.0
    eps: float = 1e-3


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class Result:
    x: np.ndarray  # (M, D) aligned target shape
    y: np.ndarray  # (M, D) deformed source shape
    u: np.ndarray  # (M, D) normalised deformed shape
    v: np.ndarray  # (M, D) displacement vectors
    w: np.ndarray  # (M,) match weights
    a: np.ndarray  # (M,) mixing coefficients
    sgm: np.ndarray  # (M,) posterior covariance
    s: float  # scale factor
    R: np.ndarray  # (D, D) rotation matrix
    t: np.ndarray  # (D,) translation vector
    r: float  # residual s.d.
    e: np.ndarray  # (Df,) residual s.d. of functions
    Np: float  # estimated #matched points
    n_loops: int  # actual number of iterations
    trajectory_x: np.ndarray | None = None  # (nlp, M, D)
    trajectory_y: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _lnvolume(X: np.ndarray) -> float:
    """Log bounding-box volume of (N, D) point set.

    Computes sum_d(log(max_d - min_d)).
    """
    mins = X.min(axis=0)
    maxs = X.max(axis=0)
    widths = maxs - mins
    return float(np.sum(np.log(np.maximum(widths, 1e-300))))


def _volume(X: np.ndarray) -> float:
    return np.exp(_lnvolume(X))


def _encode_lowrank(
    E: np.ndarray,  # (M, D) or (M*D, 1) if ssm
    w: np.ndarray,  # (M,)
    s: float,
    r: float,
    L: np.ndarray,  # (K,)
    Q: np.ndarray,  # (M, K)
    lmd: float,
    ssm: bool = False,
) -> np.ndarray:
    """Solve for low-rank coefficients B (K, D)."""
    M_orig, D_orig = E.shape
    if ssm:
        E = E.reshape(-1, 1)  # (M*D, 1)
        w_exp = np.repeat(w, D_orig)
        M = M_orig * D_orig
        D = 1
    else:
        w_exp = w
        M = M_orig
        D = D_orig
    K = len(L)
    cc = lmd * (r / s) ** 2

    # C[m, k] = w[m] * Q[m, k]
    C = w_exp[:, np.newaxis] * Q[:M, :K]  # (M, K)

    # B = C^T @ E   => (K, D)
    B = C.T @ E

    # A = C^T @ Q + diag(cc / L)   => (K, K)
    A = Q[:M, :K].T @ C
    A[np.arange(K), np.arange(K)] += cc / L

    # solve A @ B_new = B_old   (Cholesky)
    cf = cho_factor(A)
    B = cho_solve(cf, B)  # (K, D)

    # W = (w * E - C @ B) / cc
    W = w_exp[:, np.newaxis] * E - C @ B
    W /= cc

    # B_final[k, d] = L[k] * sum_m Q[m,k] * W[m, d]
    B = L[:, np.newaxis] * (Q[:M, :K].T @ W)

    if ssm:
        B = B.reshape(K, D_orig)  # restore

    return B


def _decode_lowrank(
    Y: np.ndarray,  # (M, D)
    Q: np.ndarray,  # (M, K) or (N, K) for interpolation
    B: np.ndarray,  # (K, D)
    ssm: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode displacement v and deformed shape u from coefficients B."""
    # v = Q @ B,  u = Y + v
    if ssm:
        Np, D = Y.shape
        v = (Q[:, : B.shape[0]] @ B).reshape(Np, D)
    else:
        v = Q[:, : B.shape[0]] @ B
    u = Y + v
    return u, v


def _invert_transform(
    y: np.ndarray,  # (M, D)
    s: float,
    R: np.ndarray,  # (D, D)
    t: np.ndarray,  # (D,)
    affine: bool = False,
) -> np.ndarray:
    """Inverse of the similarity / affine transformation.

    Returns z such that y = s*R*z + t  =>  z = R^T (y - t) / s
    (or for affine: R*z = y - t).
    """
    yt = y - t  # (M, D)
    if affine:
        assert abs(s - 1.0) < 1e-12
        # solve R @ z.T = yt.T  =>  z = (solve(R, yt.T)).T
        z = solve(R, yt.T).T
    else:
        z = (yt @ R) / s  # R^T @ (yt) / s  (since (yt @ R) == (R.T @ yt.T).T)
    return z


# ---------------------------------------------------------------------------
# Main registration function
# ---------------------------------------------------------------------------


def register(
    X: np.ndarray,
    Y: np.ndarray,
    sz: ProblemSize,
    pm: Params,
    fx: np.ndarray | None = None,
    fy: np.ndarray | None = None,
    LQ: tuple[np.ndarray, np.ndarray] | None = None,
    rng: MT19937_64 | None = None,
) -> Result:
    """Run the BCPD variational Bayes registration loop.

    Parameters
    ----------
    X : (N, D)  target point set
    Y : (M, D)  source point set
    sz : size information
    pm : parameters
    fx, fy : optional function values  (N, Df), (M, Df)
    LQ : (L_array, Q_array) pre-computed geodesic/SSM decomposition
    rng : random generator

    Returns
    -------
    Result
    """
    if rng is None:
        seed = pm.rns if pm.rns else int(time.time())
        rng = MT19937_64(seed)

    D, M, N, K, J = sz.D, sz.M, sz.N, sz.K, sz.J
    Df = sz.Df
    omg, lmd, kpa, cnv = pm.omg, pm.lmd, pm.kpa, pm.cnv
    bet, nlp = pm.bet, pm.nlp
    opt = pm.opt
    affine = bool(opt & OPT_AFFIN)
    ssm = bool(pm.fn[COV_LQ]) if pm.fn[COV_LQ] else False
    zeta = pm.eta * (D / Df) if Df else 0.0
    db = bool(opt & OPT_DBIAS)

    # --- initialisation ----------------------------------------------------
    a = np.full(M, 1.0 / M)
    sgm = np.zeros(M)
    s = 1.0
    R = np.eye(D)
    t = np.zeros(D)
    y = Y.copy()  # (M, D) deformed source
    b = np.ones(M)

    # initial residual r
    r = 0.0
    for d in range(D):
        r += N * np.sum(Y[:, d] ** 2) + M * np.sum(X[:, d] ** 2) - 2 * np.sum(Y[:, d]) * np.sum(X[:, d])
    r = np.sqrt(max(r / (M * N * D), 0.0)) * pm.gma

    # initial function residual e
    e = np.zeros(Df)
    if Df and fx is not None and fy is not None:
        for d in range(Df):
            val = N * np.sum(fy[:, d] ** 2) + M * np.sum(fx[:, d] ** 2) - 2.0 * np.sum(fy[:, d]) * np.sum(fx[:, d])
            e[d] = np.sqrt(max(val / (M * N), 0.0)) * pm.gma
        if opt & OPT_ISOVF:
            ev = np.sqrt(np.sum(e**2) / Df)
            e[:] = ev

    # adaptive outlier probability
    vol = _volume(X)
    pout = np.full(N, 1.0 / max(vol, 1e-300))
    if Df and fx is not None:
        if 0 < Df <= 10:
            fvol = np.exp(zeta * _lnvolume(fx))
            pout *= 1.0 / max(fvol, 1e-300)
        elif Df > 10:
            mf = mvmean(fx)
            vf = mvsdev(fx)
            for n in range(N):
                pout[n] *= np.exp(zeta * lnnormd(fx[n], mf, vf))

    # Build KD-tree on target if using local acceleration
    tree_X = KDTree(X) if (opt & OPT_LOCAL) else None

    # Nyström sample indices for gaussprod (C: allocated/generated before gramdecomp)
    nystrom_ids = None
    if J:
        perm = rng.permutation(M + N)
        nystrom_ids = perm[:J]

    # Gram matrix G or low-rank Q, L
    Q_mat = None  # (M, K)
    L_vec = None  # (K,)
    G_mat = None  # (M, M)

    nonrigid_only = bool(opt & OPT_NONRG)
    if not nonrigid_only:
        if K > 0:
            if LQ is not None:
                L_vec, Q_mat = LQ
            else:
                Q_mat, L_vec = gramdecomp(Y, K, bet, kernel_fn=KERNEL_FUNCS[pm.G], rng=rng)
        else:
            G_mat = kernel_matrix(Y, Y, pm.G, bet)  # (M, M)

    u = Y.copy()

    # trajectories
    save_traj_x = bool(opt & OPT_PATHX)
    save_traj_y = bool(opt & OPT_PATHY)
    traj_x = np.zeros((nlp, M, D)) if save_traj_x else None
    traj_y = np.zeros((nlp, M, D)) if save_traj_y else None

    # Working arrays
    x_out = np.zeros((M, D))
    v = np.zeros((M, D))
    w = np.zeros(M)
    Np = 0.0
    rold = 1e100
    n_loops = 0

    hf_vec = np.zeros(Df) if Df else None

    # -----------------------------------------------------------------------
    #  VB optimisation loop
    # -----------------------------------------------------------------------
    for lp in range(nlp):
        # -- update x, w (correspondence) ----------------------------------
        local = r < pm.btn
        use_local = local and bool(opt & OPT_LOCAL)

        det_ = np.exp(lnidet(r, D) + (zeta * lnddet(e) if Df else 0.0))
        c = pout * (omg / max(1.0 - omg, 1e-300)) / max(det_, 1e-300)  # (N,)
        if Df:
            hf_vec = e / np.sqrt(max(zeta, 1e-300))
        b = a * np.exp(-(D / 2.0) * sgm * (s / max(r, 1e-300)) ** 2)

        # Build tree on y for transpose gaussprod
        tree_Y = KDTree(y) if use_local else None

        # transpose gaussprod: q[n] = sum_m b[m]*k(y[m],X[n])
        q_vec, _, _ = gaussprod(
            y,
            X,
            b,
            r,
            fy=fy,
            fx=fx,
            hf=hf_vec,
            nystrom_indices=nystrom_ids,
            tree=tree_Y if use_local else None,
            dlt=pm.dlt,
            lim=pm.lim,
            transpose=True,
        )
        q_vec = 1.0 / (q_vec + c)  # (N,)
        f_vec = 1.0 - q_vec * c  # (N,)

        # standard gaussprod: w, PX, Pfx
        w, PX, Pfx = gaussprod(
            y,
            X,
            q_vec,
            r,
            fy=fy,
            fx=fx,
            hf=hf_vec,
            nystrom_indices=nystrom_ids,
            tree=tree_X if use_local else None,
            dlt=pm.dlt,
            lim=pm.lim,
            transpose=False,
        )
        w *= b
        w = np.maximum(w, 1e-20)
        PX *= b[:, np.newaxis]
        if Pfx is not None:
            Pfx *= b[:, np.newaxis]

        Np = float(np.sum(w))
        x_out = PX / w[:, np.newaxis]  # (M, D)

        # save trajectory
        if save_traj_x:
            traj_x[lp] = x_out
        if save_traj_y:
            traj_y[lp] = y

        # -- update u, v (deformation) -------------------------------------
        if not nonrigid_only:
            cc = lmd * (r / max(s, 1e-300)) ** 2
            ix = _invert_transform(x_out, s, R, t, affine=affine)
            E = ix - Y  # (M, D)

            if K > 0:
                B = _encode_lowrank(E, w, s, r, L_vec, Q_mat, lmd, ssm=ssm)
                u, v = _decode_lowrank(Y, Q_mat, B, ssm=ssm)
            else:
                # full rank: solve (G + diag(cc/w)) @ W = E   where E[m,d] stored as (M,D)
                G1 = G_mat.copy()
                G1[np.arange(M), np.arange(M)] += cc / w
                E_solve = E.copy()  # (M, D)
                # solve G1 @ W = E
                cf = cho_factor(G1)
                W_coeff = cho_solve(cf, E_solve)  # (M, D)
                u = Y + G_mat @ W_coeff  # (M, D)
                v = np.zeros_like(Y)

                if db:
                    # posterior covariance
                    G2 = G_mat.copy()
                    G2_solved = cho_solve(cf, G2)  # G1^{-1} @ G
                    sgm = np.diag(G2_solved) * (r / max(s, 1e-300)) ** 2 / w
        else:
            u = Y.copy()

        # -- update a (mixing coefficients) ---------------------------------
        if kpa > ZERO:
            a = np.exp(_digamma(kpa + w) - _digamma(Np + kpa * M))

        # -- update s, R, t (transformation) --------------------------------
        if not ((opt & OPT_NOSIM) and not affine):
            # weighted centres
            ub = np.sum(u * w[:, np.newaxis], axis=0) / Np
            xb = np.sum(x_out * w[:, np.newaxis], axis=0) / Np

            # Sxu = sum w[m] (x[m]-xb)(u[m]-ub)^T
            dx = x_out - xb  # (M, D)
            du = u - ub  # (M, D)
            Sxu = (dx * w[:, np.newaxis]).T @ du  # (D, D)

            if affine:
                # Suu
                Suu = (du * w[:, np.newaxis]).T @ du  # (D, D)
                # A = Sxu @ Suu^{-1}
                R = solve(Suu, Sxu.T, assume_a="pos").T
            else:
                # SVD-based rotation
                Suu = (du * w[:, np.newaxis]).T @ du
                psi_vals, psi_vecs = np.linalg.eigh(Sxu.T @ Sxu)

                phi = Sxu @ psi_vecs / np.sqrt(np.maximum(psi_vals, 1e-300))  # (D, D)

                R = phi @ psi_vecs.T

                # check determinant sign
                det_R = np.linalg.det(R)
                if det_R < 0:
                    phi[:, -1] *= -1
                    R = phi @ psi_vecs.T

                # scale
                tr_val = db * np.sum(sgm) * D / Np if db else 0.0
                c1 = np.sum(R * Sxu)
                c2 = np.sum(w[:, np.newaxis] * du**2) + tr_val
                s = 1.0 if (opt & OPT_NOSCL) else c1 / max(c2, 1e-300)

            # translation
            t = xb - s * R @ ub

        # y = s * R @ u + t
        y = (u @ R.T) * s + t  # (M, D)

        # -- update residual ------------------------------------------------
        rold = r
        r2 = 0.0
        if db:
            r2 += s**2 * np.sum(sgm) * D
        r2 += np.sum(X**2 * f_vec[:, np.newaxis])
        r2 += np.sum(y**2 * w[:, np.newaxis])
        r2 -= 2.0 * np.sum(PX * y)

        if Np <= 0:
            raise RuntimeError("Np became negative.")
        r2 /= Np * D
        r = np.sqrt(max(abs(r2), 0.0))
        diff = abs(rold - r)

        if lp > pm.llp and (r < cnv or diff < cnv):
            if kpa > ZERO:
                a = (kpa + w) / (kpa * M + Np)
            n_loops = lp + 1
            break

        # update function residual e
        if Df and fx is not None and fy is not None and Pfx is not None:
            for d in range(Df):
                ed = np.sum(fx[:, d] ** 2 * f_vec) + np.sum(fy[:, d] ** 2 * w) - 2.0 * np.sum(Pfx[:, d] * fy[:, d])
                e[d] = np.sqrt(max(abs(ed / Np), 0.0)) + pm.fpv
            if opt & OPT_ISOVF:
                ev = np.sqrt(np.sum(e**2) / Df)
                e[:] = ev

        if not (opt & OPT_QUIET):
            if opt & OPT_HISTO:
                eb = np.sqrt(np.sum(e**2) / max(Df, 1)) if Df else 0
                print(f"  loop={lp+1:03d}  N_hat={Np:.6f}  sigma={r:.6f}" + (f"  diff={diff:.6f}" if lp else ""))

        n_loops = lp + 1
    else:
        n_loops = nlp

    return Result(
        x=x_out,
        y=y,
        u=u,
        v=v,
        w=w,
        a=a,
        sgm=sgm,
        s=s,
        R=R,
        t=t,
        r=r,
        e=e,
        Np=Np,
        n_loops=n_loops,
        trajectory_x=traj_x[:n_loops] if traj_x is not None else None,
        trajectory_y=traj_y[:n_loops] if traj_y is not None else None,
    )
