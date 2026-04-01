"""File I/O utilities for point-set data.

All point arrays use shape ``(N, D)`` where each row is one point.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def load_points(filename: str | Path) -> np.ndarray:
    """Read a whitespace-delimited text file into an (N, D) float64 array."""
    path = Path(filename)
    if not path.exists():
        raise FileNotFoundError(f"File '{filename}': Not found.")
    return np.loadtxt(path, dtype=np.float64)


def write_txt(filename: str | Path, data: np.ndarray, fmt: str = "%.15e") -> None:
    """Write a 2-D array to a tab-delimited text file."""
    np.savetxt(filename, np.atleast_2d(data), fmt=fmt, delimiter="\t")


def write_bin(filename: str | Path, data: np.ndarray) -> None:
    """Write a 2-D array to a binary file (int32 M, int32 N, then float64 data)."""
    data = np.atleast_2d(data)
    M, N = data.shape
    with open(filename, "wb") as fp:
        fp.write(struct.pack("ii", M, N))
        fp.write(data.astype(np.float64).tobytes())


def read_bin(filename: str | Path) -> np.ndarray:
    """Read a binary file written by ``write_bin`` and return an (M, N) array."""
    with open(filename, "rb") as fp:
        M, N = struct.unpack("ii", fp.read(8))
        buf = np.frombuffer(fp.read(M * N * 8), dtype=np.float64)
    return buf.reshape(M, N)


def write_array(filename: str | Path, data: np.ndarray, fmt: str = "%.15e") -> None:
    """Write a 2-D array to .txt or .bin based on file extension."""
    ext = Path(filename).suffix.lower()
    if ext == ".bin":
        write_bin(filename, data)
    elif ext == ".txt":
        write_txt(filename, data, fmt)
    else:
        raise ValueError(f"Unsupported extension: {ext}")


def save_array(
    prefix: str,
    suffix: str,
    var: np.ndarray,
    fmt: str = "%.15e",
    transpose: bool = False,
) -> None:
    """Save a variable to ``<prefix><suffix>`` (txt or bin).

    Parameters
    ----------
    prefix : str
        Filename prefix (e.g. ``"output_"``).
    suffix : str
        Filename suffix (e.g. ``"y.txt"``).
    var : np.ndarray
        2-D array to save.  Shape ``(N, D)`` by default.
    fmt : str
        Format string for text output.
    transpose : bool
        If True, transpose before saving.
    """
    data = var.T if transpose else var
    write_array(prefix + suffix, np.atleast_2d(data), fmt)


def read_optpath_bin(filename: str | Path):
    """Read an optimization-path binary file.

    Format: int32 N, int32 D, int32 M, int32 L, then L frames of
    (N*D + M*D) float64 values.

    Returns
    -------
    N, D, M, L : int
    frames : np.ndarray of shape (L, (N+M)*D)
    """
    with open(filename, "rb") as fp:
        N, D, M, L = struct.unpack("iiii", fp.read(16))
        total = L * (N + M) * D
        buf = np.frombuffer(fp.read(total * 8), dtype=np.float64)
    return N, D, M, L, buf.reshape(L, (N + M) * D)
