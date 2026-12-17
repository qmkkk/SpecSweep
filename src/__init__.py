"""SpecSweep research implementation."""

import os

# Anaconda MKL and PyTorch ship separate OpenMP runtimes on Windows.
if os.name == "nt":
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
