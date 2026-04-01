"""Main entry point for the pybcpd command-line tool.

Usage::

    python -m pybcpd -xdata/fish-x.txt -ydata/fish-y.txt -w0.1 -b2 -l2
"""

from __future__ import annotations

import sys
import time

import numpy as np

from .bcpd import ProblemSize
from .bcpd import register as _register
from .cli import parse_args
from .geokdecomp import geokdecomp
from .graph import SparseGraph
from .info import (
    COV_LQ,
    FACE_Y,
    FUNC_X,
    FUNC_Y,
    OPT_AFFIN,
    OPT_AUGKD,
    OPT_DBIAS,
    OPT_INFO,
    OPT_LOCAL,
    OPT_NONRG,
    OPT_PATHX,
    OPT_PATHY,
    OPT_PFLOG,
    OPT_QUIET,
    OPT_SAVEA,
    OPT_SAVEC,
    OPT_SAVEE,
    OPT_SAVEP,
    OPT_SAVET,
    OPT_SAVEV,
    OPT_SAVEX,
    OPT_SAVEY,
    SOURCE,
    TARGET,
)
from .interpolation import interpolate1, interpolate2, interpolate_x
from .io import load_points, write_txt
from .kdtree import KDTree
from .kernels import gauss_scalar as _gauss_scalar
from .mt19937_64 import MT19937_64
from .normalization import denormalize, normalize, normalizer
from .sampling import downsample, vgisample


def _volume(X: np.ndarray) -> float:
    """Approximate bounding-box volume of point set *X* (N, D)."""
    D = X.shape[1]
    mn = X.min(axis=0)
    mx = X.max(axis=0)
    v = 1.0
    for d in range(D):
        v *= mx[d] - mn[d]
    return max(v, 1e-300)


def save_corresp(
    prefix: str,
    X: np.ndarray,
    y: np.ndarray,
    a: np.ndarray,
    sgm: np.ndarray,
    s: float,
    r: float,
    sz,
    pm,
) -> None:
    """Save correspondence files (P.txt, c.txt, e.txt)."""
    D, M, N = sz.D, sz.M, sz.N
    omg = pm.omg
    dlt = pm.dlt
    rad = dlt * r
    db = bool(pm.opt & OPT_DBIAS)

    tree = KDTree(y)
    vol = _volume(X)
    c_const = ((2 * np.pi * r**2) ** (0.5 * D)) * omg / (vol * (1 - omg))

    fp_P = open(prefix + "P.txt", "w") if pm.opt & OPT_SAVEP else None
    fp_e = open(prefix + "e.txt", "w") if pm.opt & OPT_SAVEE else None
    fp_c = open(prefix + "c.txt", "w") if pm.opt & OPT_SAVEC else None

    if fp_P:
        fp_P.write("[n]\t[m]\t[probability]\n")
    if fp_e:
        fp_e.write("[n]\t[m]\t[probability]\n")
    if fp_c:
        fp_c.write("[n]\t[1/0]\n")

    for n in range(N):
        xn = X[n]
        indices = tree.eballsearch(xn, rad)
        if len(indices) == 0:
            idx, _ = tree.nnsearch(xn)
            indices = [idx]

        prob = np.empty(len(indices))
        for i, m_idx in enumerate(indices):
            g = _gauss_scalar(y[m_idx], xn, r)
            bias = np.exp(-0.5 * D * (sgm[m_idx] * s / r) ** 2) if db else 1.0
            prob[i] = a[m_idx] * g * bias

        total = prob.sum() + c_const
        prob /= total

        # best match
        best_val = c_const / total
        best_m = 0
        for i, m_idx in enumerate(indices):
            if prob[i] > best_val:
                best_val = prob[i]
                best_m = m_idx + 1  # 1-indexed

        if fp_P:
            for i, m_idx in enumerate(indices):
                if prob[i] > 1.0 / M:
                    fp_P.write(f"{n + 1}\t{m_idx + 1}\t{prob[i]:.6f}\n")
        if fp_e:
            if best_m:
                fp_e.write(f"{n + 1}\t{best_m}\t{best_val:.6f}\n")
            else:
                fp_e.write(f"{n + 1}\t{indices[0] + 1}\t{prob[0]:.6f}\n")
        if fp_c:
            fp_c.write(f"{n + 1}\t{1 if best_m else 0}\n")

    if fp_P:
        fp_P.close()
    if fp_e:
        fp_e.close()
    if fp_c:
        fp_c.close()


def main(argv: list[str] | None = None) -> None:
    pm = parse_args(argv)
    quiet = bool(pm.opt & OPT_QUIET)

    # ---- read files -------------------------------------------------------
    t0 = time.perf_counter()

    X = load_points(pm.fn[TARGET])  # (N, D)
    Y = load_points(pm.fn[SOURCE])  # (M, D)
    N, D = X.shape
    M = Y.shape[0]

    fx = fy = None
    Df = 0
    if pm.fn[FUNC_Y]:
        assert pm.fn[FUNC_X], "Function values for X required when Y given"
        fx = load_points(pm.fn[FUNC_X])  # (N, Df)
        fy = load_points(pm.fn[FUNC_Y])  # (M, Df)
        Df = fx.shape[1] if fx.ndim > 1 else 1
        if fx.ndim == 1:
            fx = fx[:, np.newaxis]
        if fy.ndim == 1:
            fy = fy[:, np.newaxis]

    # SSM (shape model)
    ssm = bool(pm.fn[COV_LQ])
    LQ_tuple = None
    if ssm:
        raw = load_points(pm.fn[COV_LQ])  # (nr, nc) transposed format
        nc = raw.shape[1] if raw.ndim > 1 else 1
        pm.K = nc
        L = raw[0, :nc]
        Q = raw[1:, :].T  # convert to (M_full, K)
        LQ_tuple = (L, Q)

    # ---- sizes ------------------------------------------------------------
    sz = ProblemSize(D=D, Df=Df, M=M, N=N, K=pm.K, J=pm.J)

    # ---- random seed ------------------------------------------------------
    seed = pm.rns if pm.rns else int(time.time())
    rng = MT19937_64(seed)

    if not quiet:
        print(f"  Target: {pm.fn[TARGET]}  [{N}, {D}]")
        print(f"  Source: {pm.fn[SOURCE]}  [{M}, {D}]")

    # ---- normalisation ----------------------------------------------------
    muX, scX, muY, scY = normalizer(X, Y, pm.nrm)
    X = normalize(X, muX, scX)
    Y = normalize(Y, muY, scY)

    if fx is not None and fy is not None:
        mufx, scfx, mufy, scfy = normalizer(fx, fy, pm.nrf)
        fx = normalize(fx, mufx, scfx)
        fy = normalize(fy, mufy, scfy)

    # ---- geodesic kernel --------------------------------------------------
    t1 = time.perf_counter()
    geok = False
    if not (pm.opt & OPT_NONRG):
        geok = (pm.nnk > 0 or bool(pm.fn[FACE_Y])) and pm.tau > 1e-5
        if geok:
            if not quiet:
                print("  Executing FPSA algorithm ... ", end="", flush=True)
            aug = bool(pm.opt & OPT_AUGKD)
            if aug:
                Z = np.hstack([Y, pm.eta * fy])
                sg = SparseGraph.from_points(Z, pm.nnk, pm.nnr if pm.nnr > 0 else np.inf)
            elif pm.nnk:
                sg = SparseGraph.from_points(Y, pm.nnk, pm.nnr if pm.nnr > 0 else np.inf)
            else:
                sg = SparseGraph.from_mesh(Y, pm.fn[FACE_Y])
            Q_geo, L_geo, K_new = geokdecomp(Y, sg, pm.K, pm.bet, pm.tau, pm.eps, rng=rng)
            pm.K = K_new
            sz.K = K_new
            LQ_tuple = (L_geo, Q_geo)
            if not quiet:
                print(f"done. (K->{K_new})")

    # ---- downsampling -----------------------------------------------------
    t2 = time.perf_counter()
    nx = pm.dwn[TARGET]
    ny = pm.dwn[SOURCE]
    rx = pm.dwr[TARGET]
    ry = pm.dwr[SOURCE]
    X0 = Y0 = fx0 = fy0 = None
    Ux = Uy = None
    N0 = N
    M0 = M

    if nx or ny:
        if not quiet:
            print("  Downsampling ...", end="", flush=True)

    if nx:
        X0 = X
        N0 = N
        if pm.vep < 0:
            Ux = downsample(X0, nx, rx, rng=rng)
        else:
            assert fx is not None
            Ux = vgisample(X0, nx, fx, rx, pm.vep, pm.vlm, rng=rng)
        X = X0[Ux]
        N = nx
        sz.N = N
        if fx is not None:
            fx0 = fx
            fx = fx0[Ux]

    if ny:
        Y0 = Y
        M0 = M
        if pm.vep < 0:
            Uy = downsample(Y0, ny, ry, rng=rng)
        else:
            assert fy is not None
            Uy = vgisample(Y0, ny, fy, ry, pm.vep, pm.vlm, rng=rng)
        Y = Y0[Uy]
        M = ny
        sz.M = M
        if fy is not None:
            fy0 = fy
            fy = fy0[Uy]

    # restrict LQ to downsampled indices
    LQ0_tuple = None
    if ny and LQ_tuple is not None:
        LQ0_tuple = LQ_tuple
        L_, Q_ = LQ_tuple
        Q_ds = Q_[Uy]
        LQ_tuple = (L_, Q_ds)

    if (nx or ny) and not quiet:
        print(" done.")

    t3 = time.perf_counter()

    # ---- main computation -------------------------------------------------
    result = _register(X, Y, sz, pm, fx=fx, fy=fy, LQ=LQ_tuple, rng=rng)

    t4 = time.perf_counter()

    # ---- save correspondence (before interpolation, on normalised data) ---
    if (pm.opt & (OPT_SAVEP | OPT_SAVEC | OPT_SAVEE)) and not (nx or ny):
        save_corresp(
            pm.fn[2],
            X,
            result.y,
            result.a,
            result.sgm,
            result.s,
            result.r,
            sz,
            pm,
        )

    # ---- interpolation ----------------------------------------------------
    if ny:
        if not quiet:
            print("  Interpolating ...", end="", flush=True)
        if LQ0_tuple is not None:
            T, V = interpolate2(
                Y0,
                result.x,
                Y,
                result.w,
                result.s,
                result.R,
                result.t,
                result.r,
                LQ0_tuple,
                Uy,
                D,
                M,
                sz.K,
                pm.lmd,
                pm.opt,
                ssm=ssm,
            )
        else:
            T, V = interpolate1(
                Y0,
                result.x,
                Y,
                result.w,
                result.s,
                result.R,
                result.t,
                result.r,
                D,
                M,
                sz.K,
                pm.bet,
                pm.lmd,
                pm.G,
                pm.opt,
                rng=rng,
            )

        # interpolate x if saving
        x_interp = None
        if pm.opt & OPT_SAVEX:
            assert X0 is not None
            x_interp = interpolate_x(T, X0, result.r)

        # restore full sizes
        y_full = T
        v_full = V
        x_full = x_interp
        X = X0
        Y = Y0
        N = N0
        M = M0
        if not quiet:
            print(" done.")
    else:
        y_full = result.y
        v_full = result.v
        x_full = result.x if (pm.opt & OPT_SAVEX) else None

    t5 = time.perf_counter()

    # ---- denormalise ------------------------------------------------------
    y_full = denormalize(y_full, muX, scX)
    if x_full is not None:
        x_full = denormalize(x_full, muX, scX)

    s_out = (scX / scY) * result.s
    v_full = v_full * scY
    t_out = scX * result.t + muX - s_out * (result.R @ muY)
    R_out = result.R.copy()
    if pm.opt & OPT_AFFIN:
        R_out = R_out * s_out

    # ---- save outputs -----------------------------------------------------
    prefix = pm.fn[2]  # OUTPUT slot

    if pm.opt & OPT_SAVEY:
        write_txt(prefix + "y.txt", y_full, fmt="%lf")
    if pm.opt & OPT_SAVEX and x_full is not None:
        write_txt(prefix + "x.txt", x_full, fmt="%lf")
    if pm.opt & OPT_SAVEV:
        write_txt(prefix + "v.txt", v_full, fmt="%lf")
    if pm.opt & OPT_SAVEA and not (nx or ny):
        write_txt(prefix + "a.txt", result.a[:, np.newaxis], fmt="%e")
    if pm.opt & OPT_SAVET:
        if pm.opt & OPT_AFFIN:
            write_txt(prefix + "A.txt", R_out, fmt="%.15lf")
        else:
            write_txt(prefix + "s.txt", np.array([[s_out]]), fmt="%.15lf")
            write_txt(prefix + "R.txt", R_out, fmt="%.15lf")
        write_txt(prefix + "t.txt", t_out.reshape(1, -1), fmt="%.15lf")

    if pm.opt & OPT_INFO:
        with open(prefix + "info.txt", "w") as fp:
            fp.write(f"loops\t{result.n_loops}\n")
            fp.write(f"sigma\t{result.r:.6f}\n")
            fp.write(f"N_hat\t{result.Np:.6f}\n")

    t6 = time.perf_counter()

    if not quiet:
        print(f"\n  Computing Time:")
        if geok:
            print(f"    FPSA algorithm:  {t2 - t1:.3f} s")
        if nx or ny:
            print(f"    Downsampling:    {t3 - t2:.3f} s")
        print(f"    VB Optimisation: {t4 - t3:.3f} s")
        if ny:
            print(f"    Interpolation:   {t5 - t4:.3f} s")
        print(f"    File reading:    {t1 - t0:.3f} s")
        print(f"    File writing:    {t6 - t5:.3f} s")
        print()


if __name__ == "__main__":
    main()
