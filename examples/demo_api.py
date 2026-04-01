#!/usr/bin/env python
"""Python API example: using pybcpd programmatically."""

import numpy as np

from pybcpd.bcpd import Params, ProblemSize, register
from pybcpd.info import OPT_SAVET, OPT_SAVEY, OUTPUT, SOURCE, TARGET, ZERO
from pybcpd.io import load_points, write_txt
from pybcpd.mt19937_64 import MT19937_64
from pybcpd.normalization import denormalize, normalize, normalizer


def main():
    # Load data
    X = load_points("data/fish-x.txt")
    Y = load_points("data/fish-y.txt")
    N, D = X.shape
    M = Y.shape[0]

    # Parameters
    pm = Params()
    pm.fn = {TARGET: "", SOURCE: "", OUTPUT: "output_"}
    pm.omg = 1e-250  # omega=0
    pm.lmd = 2.0
    pm.bet = 2.0
    pm.gma = 3.0
    pm.kpa = ZERO
    pm.cnv = 1e-6
    pm.nlp = 500
    pm.llp = 30
    pm.dlt = 7.0
    pm.lim = 0.15
    pm.btn = 0.20
    pm.fpv = 0.1
    pm.eta = 1.0
    pm.eps = 1e-3
    pm.nrm = "e"
    pm.nrf = "e"
    pm.rns = 42
    pm.J = 0
    pm.K = 0
    pm.G = 0
    pm.nnk = 0
    pm.nnr = 0.0
    pm.opt = OPT_SAVEY | OPT_SAVET

    sz = ProblemSize(D=D, Df=0, M=M, N=N, K=0, J=0)
    rng = MT19937_64(pm.rns)

    # Normalize
    muX, scX, muY, scY = normalizer(X, Y, pm.nrm)
    Xn = normalize(X, muX, scX)
    Yn = normalize(Y, muY, scY)

    # Run BCPD
    result = register(Xn, Yn, sz, pm, rng=rng)

    # Denormalize
    y_out = denormalize(result.y, muX, scX)
    s_out = (scX / scY) * result.s
    t_out = scX * result.t + muX - s_out * (result.R @ muY)

    print(f"Converged in {result.n_loops} loops")
    print(f"  sigma = {result.r:.6f}")
    print(f"  Np    = {result.Np:.6f}")
    print(f"  s     = {s_out:.6f}")
    print(f"  R     =\n{result.R}")
    print(f"  t     = {t_out}")

    write_txt("output_y.txt", y_out, fmt="%lf")
    print("\nSaved output_y.txt")


if __name__ == "__main__":
    main()
