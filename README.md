# pybcpd — Bayesian Coherent Point Drift (Python)

A pure-Python implementation of **BCPD** (Bayesian Coherent Point Drift),
**GBCPD** (Geodesic BCPD), **BCPD++** (accelerated BCPD with downsampling),
and **DET** (Domain Elastic Transform).

## Features

| Algorithm  | Description                                                      |
| ---------- | ---------------------------------------------------------------- |
| **BCPD**   | Non-rigid / rigid / affine point set registration                |
| **GBCPD**  | Geodesic kernel variant for shapes with neighboring parts        |
| **BCPD++** | Accelerated registration via downsampling + interpolation        |
| **DET**    | Function registration (images, audio signals, shape descriptors) |

**Supported transformation models:**

- `sR(y+v)+t` — similarity + non-rigid (default)
- `A(y+v)+t` — affine + non-rigid
- `sRy+t` — similarity
- `Ry+t` — rigid
- `Ay+t` — affine
- `y+v` — non-rigid only

## Installation

```bash
pip install .
```

Or in development mode:

```bash
pip install -e ".[dev]"
```

**Requirements:** Python ≥ 3.9, NumPy ≥ 1.22, SciPy ≥ 1.8

## Quick Start

### Command-Line Interface

```bash
# Non-rigid registration (2D fish)
python -m pybcpd -xdata/fish-x.txt -ydata/fish-y.txt -w0.1 -b2 -l2 -g3 -c1e-6 -n500 -h -syT

# Rigid registration
python -m pybcpd -xdata/fish-x.txt -ydata/fish-y.txt -Tr -g3 -c1e-6 -n500 -syT

# 3D bunny with low-rank acceleration
python -m pybcpd -xdata/bunny-x.txt -ydata/bunny-y.txt -b2 -l2 -g3 -K50 -J100 -p -r42 -c1e-6 -n500 -h -syT
```

### Python API

```python
import numpy as np
from pybcpd.bcpd import Params, ProblemSize, register
from pybcpd.normalization import normalizer, normalize, denormalize
from pybcpd.mt19937_64 import MT19937_64
from pybcpd.io import load_points

X = load_points("data/fish-x.txt")  # (N, D) target
Y = load_points("data/fish-y.txt")  # (M, D) source

# Set up parameters (see full option list below)
pm = Params()
pm.omg = 0.1; pm.lmd = 2.0; pm.bet = 2.0; pm.gma = 3.0
pm.cnv = 1e-6; pm.nlp = 500

sz = ProblemSize(D=X.shape[1], Df=0, M=Y.shape[0], N=X.shape[0], K=0, J=0)
rng = MT19937_64(42)

muX, scX, muY, scY = normalizer(X, Y, "e")
Xn, Yn = normalize(X, muX, scX), normalize(Y, muY, scY)

result = register(Xn, Yn, sz, pm, rng=rng)
y_out = denormalize(result.y, muX, scX)
```

See [examples/](examples/) for complete working scripts.

## Usage

```
python -m pybcpd -x <target> -y <source> [options]
```

### Input

| Flag      | Description                               |
| --------- | ----------------------------------------- |
| `-x FILE` | Target point set (N × D text matrix)      |
| `-y FILE` | Source point set (M × D text matrix)      |
| `-X FILE` | Target function values (N × D', DET only) |
| `-Y FILE` | Source function values (M × D', DET only) |
| `-C FILE` | Shape covariance `[L';Q]` (DLD only)      |

### Tuning Parameters

| Flag | Symbol     | Default | Description                                         |
| ---- | ---------- | ------- | --------------------------------------------------- |
| `-w` | ω (omega)  | 0.0     | Outlier probability in (0, 1)                       |
| `-l` | λ (lambda) | 2.0     | Smoothness; expected drift length = √(D/λ)          |
| `-b` | β (beta)   | 2.0     | Gaussian kernel width                               |
| `-g` | γ (gamma)  | 1.0     | Initial alignment weight (2–10 for large rotations) |
| `-k` | κ (kappa)  | ∞       | Dirichlet prior on mixing coefficients              |
| `-j` | η (eta)    | 1.0     | Spatial–functional balance (DET only)               |

### Transformation Models

| Flag    | Model               |
| ------- | ------------------- |
| `-Tsrn` | sR(y+v)+t (default) |
| `-Tan`  | A(y+v)+t            |
| `-Ta`   | Ay+t                |
| `-Tsr`  | sRy+t               |
| `-Tr`   | Ry+t                |
| `-Tn`   | y+v                 |

### Acceleration

| Flag      | Description                                  |
| --------- | -------------------------------------------- |
| `-K INT`  | Rank for Gram matrix approximation (Nyström) |
| `-J INT`  | Nyström samples for P computation            |
| `-p`      | Enable KD-tree local acceleration            |
| `-r INT`  | Random seed (for reproducibility)            |
| `-D SPEC` | Downsampling, e.g. `-DB,5000,0.08`           |
| `-A`      | Shorthand for `-K70 -J300 -p`                |

### Convergence

| Flag | Default | Description           |
| ---- | ------- | --------------------- |
| `-c` | 1e-4    | Convergence tolerance |
| `-n` | 500     | Maximum VB iterations |
| `-N` | 30      | Minimum VB iterations |

### Normalization

| Flag  | Description                               |
| ----- | ----------------------------------------- |
| `-ue` | Normalize X and Y independently (default) |
| `-ux` | Normalize both using X's statistics       |
| `-uy` | Normalize both using Y's statistics       |
| `-un` | Skip normalization                        |

### Output

| Flag        | Description                              |
| ----------- | ---------------------------------------- |
| `-o PREFIX` | Output file prefix (default: `output_`)  |
| `-sy`       | Save deformed shape y                    |
| `-sx`       | Save aligned target x                    |
| `-sv`       | Save displacement v                      |
| `-sa`       | Save mixing coefficients α               |
| `-sT`       | Save transformation (s, R, t or A, t)    |
| `-sA`       | Save all variables                       |
| `-h`        | History mode (print per-loop statistics) |
| `-q`        | Quiet mode                               |

### Geodesic Kernel (GBCPD)

```bash
# With mesh file
python -m pybcpd -x X.txt -y Y.txt -Ggeodesic,0.2,triangles.txt -K70 -b2 ...

# With k-NN graph
python -m pybcpd -x X.txt -y Y.txt -Ggeodesic,0.2,8,0.15 -K70 -b2 ...
```

## Demo Data

The `data/` directory contains small datasets for testing:

| File          | Points | Dims | Description                |
| ------------- | ------ | ---- | -------------------------- |
| `fish-x.txt`  | 91     | 2    | Fish target (2D)           |
| `fish-y.txt`  | 91     | 2    | Fish source (2D)           |
| `bunny-x.txt` | 8171   | 3    | Stanford Bunny target (3D) |
| `bunny-y.txt` | 8171   | 3    | Stanford Bunny source (3D) |

Larger datasets are available from the
[C implementation repository](https://github.com/ohirose/bcpd).

## References

- O. Hirose,
  "[Geodesic-Based Bayesian Coherent Point Drift](https://ieeexplore.ieee.org/document/9918058),"
  IEEE TPAMI, Oct 2022.
- O. Hirose,
  "[Acceleration of non-rigid point set registration with downsampling and Gaussian process regression](https://ieeexplore.ieee.org/document/9290402),"
  IEEE TPAMI, Dec 2020.
- O. Hirose,
  "[A Bayesian formulation of coherent point drift](https://ieeexplore.ieee.org/document/8985307),"
  IEEE TPAMI, Feb 2020.

## License

MIT License. See [LICENSE](LICENSE) for details.

## Acknowledgements

This library implements the algorithms developed by Osamu Hirose.
The original C implementation is available at
<https://github.com/ohirose/bcpd> and is also distributed under the
MIT License. Copyright (c) Osamu Hirose.
