"""Command-line option parsing."""

from __future__ import annotations

import sys

from .bcpd import Params, ProblemSize
from .info import (
    COV_LQ,
    FACE_Y,
    FUNC_X,
    FUNC_Y,
    OPT_ACCEL,
    OPT_AFFIN,
    OPT_AUGKD,
    OPT_DBIAS,
    OPT_HISTO,
    OPT_INFO,
    OPT_ISOVF,
    OPT_LOCAL,
    OPT_NONRG,
    OPT_NOSCL,
    OPT_NOSIM,
    OPT_NWARN,
    OPT_PATHX,
    OPT_PATHY,
    OPT_PFLOG,
    OPT_QUIET,
    OPT_SAVE,
    OPT_SAVEA,
    OPT_SAVEC,
    OPT_SAVEE,
    OPT_SAVEP,
    OPT_SAVET,
    OPT_SAVEV,
    OPT_SAVEX,
    OPT_SAVEY,
    OPT_VTIME,
    OUTPUT,
    SOURCE,
    TARGET,
    ZERO,
    print_usage,
)


def _parse_kernel(pm: Params, arg: str) -> None:
    """Parse ``-G`` argument (kernel specification)."""
    if arg[0].lower() != "g":
        pm.G = int(arg)
        return
    parts = arg.split(",", 1)
    if len(parts) < 2:
        raise SystemExit("ERROR: -G: Arguments are wrongly specified.")
    rest = parts[1]
    if ".txt" in rest:
        # geodesic with mesh file: geo,tau,triangles.txt
        tokens = rest.split(",", 1)
        pm.tau = float(tokens[0])
        pm.fn[FACE_Y] = tokens[1]
    else:
        # geodesic without mesh: geo,tau,nnk,nnr
        tokens = rest.split(",")
        pm.tau = float(tokens[0])
        if len(tokens) >= 2:
            pm.nnk = int(tokens[1])
        if len(tokens) >= 3:
            pm.nnr = float(tokens[2])
    if pm.tau < 0 or pm.tau > 1:
        raise SystemExit("ERROR: tau must be in [0,1].")
    if "+" in arg and pm.nnk:
        pm.opt |= OPT_AUGKD


def _parse_downsample(pm: Params, arg: str) -> int:
    """Parse ``-D`` argument (downsampling spec)."""
    tokens = arg.split(",")
    if len(tokens) < 3:
        raise SystemExit("ERROR: -D must be 'char,int,real'.")
    c = tokens[0]
    n = int(tokens[1])
    r = float(tokens[2])
    if n <= 0:
        raise SystemExit("ERROR: -D 2nd arg must be positive.")
    if r < 0:
        raise SystemExit("ERROR: -D 3rd arg must be >= 0.")

    pm.vep = -1.0
    pm.vlm = 0.0
    if len(tokens) >= 4:
        pm.vep = float(tokens[3])
    if len(tokens) >= 5:
        pm.vlm = float(tokens[4])

    if c.isupper():
        r *= -1.0
    cl = c.lower()
    if cl not in ("x", "y", "b"):
        raise SystemExit("ERROR: -D 1st arg must be one of [x,y,b,X,Y,B].")

    if pm.vep < 0 and r < 0 and -r < 1e-2:
        r = -1e-2

    if cl == "x":
        pm.dwn[TARGET] = n
        pm.dwr[TARGET] = r
    elif cl == "y":
        pm.dwn[SOURCE] = n
        pm.dwr[SOURCE] = r
    elif cl == "b":
        pm.dwn[TARGET] = n
        pm.dwr[TARGET] = r
        pm.dwn[SOURCE] = n
        pm.dwr[SOURCE] = r

    return len(tokens)


def parse_args(argv: list[str] | None = None) -> Params:
    """Parse command-line arguments.

    Accepts flag syntax (``-x``, ``-y``, ``-w0.1``, etc.).
    Returns a populated :class:`Params`.
    """
    if argv is None:
        argv = sys.argv[1:]

    pm = Params()
    pm.fn[TARGET] = "X.txt"
    pm.fn[SOURCE] = "Y.txt"
    pm.fn[OUTPUT] = "output_"
    pm.fn[FACE_Y] = ""
    pm.fn[FUNC_Y] = ""
    pm.fn[FUNC_X] = ""
    pm.fn[COV_LQ] = ""
    pm.omg = 0.0
    pm.lmd = 2.0
    pm.bet = 2.0
    pm.gma = 1.0
    pm.kpa = ZERO
    pm.cnv = 1e-4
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
    pm.rns = 0
    pm.J = 0
    pm.K = 0
    pm.G = 0
    pm.nnk = 0
    pm.nnr = 0.0
    pm.dwn = [0, 0]
    pm.dwr = [0.0, 0.0]
    pm.vep = -1.0
    pm.vlm = 0.0

    flag_f = False

    i = 0
    while i < len(argv):
        a = argv[i]
        if not a.startswith("-"):
            i += 1
            continue

        # single-character flag, value may be attached or next arg
        flag = a[1]
        val = a[2:] if len(a) > 2 else (argv[i + 1] if i + 1 < len(argv) else "")
        consumed_next = len(a) <= 2 and val != ""

        if flag == "D":
            _parse_downsample(pm, val)
        elif flag == "G":
            _parse_kernel(pm, val)
        elif flag == "j":
            pm.eta = float(val)
        elif flag == "t":
            pm.fpv = float(val)
        elif flag == "z":
            pm.eps = float(val)
        elif flag == "b":
            pm.bet = float(val)
        elif flag == "w":
            pm.omg = float(val)
        elif flag == "l":
            pm.lmd = float(val)
        elif flag == "k":
            pm.kpa = float(val)
        elif flag == "g":
            pm.gma = float(val)
        elif flag == "d":
            pm.dlt = float(val)
        elif flag == "e":
            pm.lim = float(val)
        elif flag == "f":
            pm.btn = float(val)
            flag_f = True
        elif flag == "c":
            pm.cnv = float(val)
        elif flag == "n":
            pm.nlp = int(val)
        elif flag == "N":
            pm.llp = int(val)
        elif flag == "K":
            pm.K = int(val)
        elif flag == "J":
            pm.J = int(val)
        elif flag == "r":
            pm.rns = int(val)
        elif flag == "u":
            pm.nrm = val[0] if val else "e"
        elif flag == "U":
            pm.nrf = val[0] if val else "e"
        elif flag == "h":
            pm.opt |= OPT_HISTO
            consumed_next = False
        elif flag == "a":
            pm.opt |= OPT_DBIAS
            consumed_next = False
        elif flag == "p":
            pm.opt |= OPT_LOCAL
            consumed_next = False
        elif flag == "q":
            pm.opt |= OPT_QUIET
            consumed_next = False
        elif flag == "A":
            pm.opt |= OPT_ACCEL
            consumed_next = False
        elif flag == "W":
            pm.opt |= OPT_NWARN
            consumed_next = False
        elif flag == "i":
            pm.opt |= OPT_ISOVF
            consumed_next = False
        elif flag == "o":
            pm.fn[OUTPUT] = val
        elif flag == "x":
            pm.fn[TARGET] = val
        elif flag == "y":
            pm.fn[SOURCE] = val
        elif flag == "X":
            pm.fn[FUNC_X] = val
        elif flag == "Y":
            pm.fn[FUNC_Y] = val
        elif flag == "C":
            pm.fn[COV_LQ] = val
        elif flag == "v":
            print_usage()
            raise SystemExit(0)
        elif flag == "T":
            if "a" in val:
                pm.opt |= OPT_AFFIN
            if "s" not in val:
                pm.opt |= OPT_NOSCL
            if "n" not in val:
                pm.opt |= OPT_NONRG
            if "r" not in val:
                pm.opt |= OPT_NOSIM
        elif flag == "s":
            if "A" in val:
                pm.opt |= OPT_SAVE
            if "x" in val:
                pm.opt |= OPT_SAVEX
            if "y" in val:
                pm.opt |= OPT_SAVEY
            if "v" in val:
                pm.opt |= OPT_SAVEV
            if "a" in val:
                pm.opt |= OPT_SAVEA
            if "c" in val:
                pm.opt |= OPT_SAVEC
            if "e" in val:
                pm.opt |= OPT_SAVEE
            if "P" in val:
                pm.opt |= OPT_SAVEP
            if "T" in val:
                pm.opt |= OPT_SAVET
            if "X" in val:
                pm.opt |= OPT_PATHX
            if "Y" in val:
                pm.opt |= OPT_PATHY
            if "t" in val:
                pm.opt |= OPT_PFLOG
            if "0" in val:
                pm.opt |= OPT_VTIME
        else:
            consumed_next = False

        i += 1 + (1 if consumed_next else 0)

    # ---- post-processing --------------------------------------------------
    if pm.opt & OPT_AFFIN:
        pm.opt |= OPT_NOSIM | OPT_NOSCL
    if (pm.opt & OPT_NONRG) and (pm.opt & OPT_NOSCL):
        if pm.nrm == "e":
            pm.nrm = "y"
    if pm.opt & OPT_ACCEL:
        pm.J = 300
        pm.K = 100
        pm.opt |= OPT_LOCAL
    if pm.opt & OPT_SAVE:
        pm.opt |= OPT_SAVEX | OPT_SAVEC | OPT_SAVEP | OPT_SAVEA | OPT_PFLOG | OPT_SAVEY | OPT_SAVEV | OPT_SAVEE | OPT_SAVET | OPT_PATHY
    pm.opt |= OPT_SAVEY | OPT_INFO
    if pm.omg == 0.0:
        pm.omg = 1e-250
    if pm.llp > pm.nlp:
        pm.llp = pm.nlp
    if pm.fn[FUNC_Y] and not flag_f:
        pm.btn = 0.35

    return pm
