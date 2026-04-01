#!/usr/bin/env python
"""Rigid point set registration.

Registers the 2D fish source shape to the target shape using rigid transformation (Ry+t).
"""

import subprocess
import sys

cmd = [
    sys.executable,
    "-m",
    "pybcpd",
    "-xdata/fish-x.txt",
    "-ydata/fish-y.txt",
    "-w0.0",
    "-l2.0",
    "-g3.0",
    "-Tr",
    "-c1e-6",
    "-n500",
    "-h",
    "-syT",
]
print("Running:", " ".join(cmd))
subprocess.run(cmd)

print("\nOutputs: output_y.txt, output_s.txt, output_R.txt, output_t.txt")
