"""Version, help text, and option flag constants."""

from __future__ import annotations

VERSION = "0.98"
DATE = "2026/01/02"

# Option flag constants
OPT_LOCAL = 1 << 0
OPT_QUIET = 1 << 1
OPT_DBIAS = 1 << 2
OPT_HISTO = 1 << 3
OPT_SAVE = 1 << 4
OPT_SAVEX = 1 << 5
OPT_SAVEY = 1 << 6
OPT_SAVEV = 1 << 8
OPT_SAVEC = 1 << 9
OPT_SAVEE = 1 << 10
OPT_SAVET = 1 << 11
OPT_SAVEA = 1 << 12
OPT_SAVEP = 1 << 13
OPT_AUGKD = 1 << 14
OPT_PATHX = 1 << 15
OPT_PATHY = 1 << 16
OPT_INFO = 1 << 17
OPT_ACCEL = 1 << 18
OPT_PFLOG = 1 << 19
OPT_VTIME = 1 << 20
OPT_NWARN = 1 << 21
OPT_ISOVF = 1 << 22
OPT_AFFIN = 1 << 23
OPT_NOSIM = 1 << 24
OPT_NONRG = 1 << 25
OPT_NOSCL = 1 << 26

# File slot indices
SOURCE = 0
TARGET = 1
OUTPUT = 2
FACE_Y = 3
FUNC_Y = 4
FUNC_X = 5
COV_LQ = 6

ZERO = 1e-8

USAGE_TEXT = f"""\

 pybcpd version {VERSION} ({DATE}).
 Python port of BCPD. Copyright (c) Osamu Hirose

 This software contains the following algorithms:
  o------------------------------------------------------------------------o
  | DET     | Domain elastic transform                                     |
  | BCPD    | Bayesian coherent point drift                                |
  | GBCPD   | Geodesic-based BCPD                                          |
  | DLD     | Dependent landmark drift                                     |
  o------------------------------------------------------------------------o
  * All algorithms can be accelerated by downsampling & interpolation.

 USAGE:
  Shape registration (BCPD/GBCPD):
  o------------------------------------------------------------------------o
  | pybcpd -x <target point set> -y <source point set> (+ options)        |
  o------------------------------------------------------------------------o

  Function registration (DET):
  o------------------------------------------------------------------------o
  | pybcpd -x <set:x> -X <set:f(x)> -y <set:y> -Y <set:f(y)> (+ options)|
  o------------------------------------------------------------------------o

  Shape model fitting (DLD):
  o------------------------------------------------------------------------o
  | pybcpd -x <target> -y <mean> -C <shape cov: [L';Q]> (+ options)      |
  o------------------------------------------------------------------------o

 OPTIONS:
  Model         -T <type:r,sr,n> r: rigid, sr: similar, n: nonrigid only
  Parameters    -w <omega>, -l <lambda>, -g <gamma> -k <kappa>
  Acceleration  -J <rank:P>, -K <rank:G>, kdtree: -p, -r <seed>
  Downsampling  -D <type:x,y,b,X,Y,B, #points, radius>.
  Kernel
    Standard:   -G <type:1,2,3> -b <beta>
    Geodesic:   -G'geo,<tau>,<triangles>'  | geo-kernel with a mesh
                -G'geo,<tau>,<nnk>,<nnr>'  | geo-kernel without a mesh
                -b <beta>, -z <epsilon>, -K <rank:G>
  Convergence   -n <#loops:max>, -N <#loops:min>, -c <tolerance>
  Normalization -u <type;e,x,y,n>
  File Output   -o <prefix>, -s <variables:y,x,v,a,c,e,T,P,Y,A(=all)>
  Terminal I/O  quiet mode: -q, history mode: -h, warning-disabled mode: -W

 DEFAULT:
  -x X.txt, -y Y.txt, -w 0, -l 2, -b 2, -n 500, -o output_, -c 1e-4, -u e
  ** All acceleration options are disabled unless specified explicitly.

 EXAMPLE:
  o------------------------------------------------------------------------o
  | pybcpd -x X.txt -y Y.txt -w0.1 -l2 -b2 -J300 -K80 -p -n90 -c1e-6 -svYP |
  o------------------------------------------------------------------------o

 REFERENCE:
 - Function registration: Domain elastic transform, under review, (DET).
 - Geodesic-based Bayesian coherent point drift, IEEE TPAMI, 2023 (GBCPD).
 - A Bayesian formulation of coherent point drift, IEEE TPAMI, 2021 (BCPD).
 - Acceleration of non-rigid point set registration with downsampling and
   Gaussian process regression, IEEE TPAMI, 2021 (BCPD++).
"""


def print_usage() -> None:
    print(USAGE_TEXT)
