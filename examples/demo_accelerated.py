#!/usr/bin/env python
"""Accelerated registration on 3D bunny data.

Uses low-rank approximation (K=50, J=100) and KD-tree acceleration (-p).
"""

import subprocess
import sys

cmd = [
    sys.executable,
    "-m",
    "pybcpd",
    "-xdata/bunny-x.txt",
    "-ydata/bunny-y.txt",
    "-w0.0",
    "-b2.0",
    "-l2.0",
    "-g3.0",
    "-K50",
    "-J100",
    "-p",
    "-c1e-6",
    "-n500",
    "-h",
    "-r42",
    "-syT",
]
print("Running:", " ".join(cmd))
subprocess.run(cmd)

print("\nOutputs: output_y.txt, output_s.txt, output_R.txt, output_t.txt")
