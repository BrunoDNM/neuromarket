"""Typed interface to the CPU kernel compiled by scripts/build_kernel.py."""
import ctypes
from pathlib import Path
import sys

import numpy as np
from numpy.ctypeslib import ndpointer


suffix = "dylib" if sys.platform == "darwin" else "so"
library_path = Path(__file__).with_name(f"libchoice.{suffix}")
try:
    library = ctypes.CDLL(str(library_path))
except OSError as error:
    raise ImportError("Build the CPU kernel with python scripts/build_kernel.py") from error

doubles = ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
bytes_array = ndpointer(dtype=np.uint8, flags=("C_CONTIGUOUS", "ALIGNED"))
pointer = ctypes.POINTER(ctypes.c_double)
library.rollout.argtypes = [ctypes.c_int, ctypes.c_size_t, ctypes.c_size_t, doubles,
                            bytes_array, doubles, doubles, pointer]
library.rollout.restype = ctypes.c_double
library.simulate.argtypes = [ctypes.c_int, ctypes.c_size_t, doubles, doubles, doubles,
                             doubles, bytes_array]
library.simulate.restype = None


def rollout(model, length, params, choices, gains, losses, out):
    if params.shape != (7,):
        raise ValueError("The kernel expects seven parameter slots")
    output = None if out is None else out.ctypes.data_as(pointer)
    return library.rollout(model, length, choices.size, params, choices, gains, losses, output)


def simulate(model, params, gains, losses, uniforms):
    n = len(uniforms)
    if params.shape != (7,) or gains.shape != (4, n) or losses.shape != (4, n):
        raise ValueError("The kernel expects seven parameter slots and four payoff sequences")
    choices = np.empty(n, dtype=np.uint8)
    library.simulate(model, n, params, gains, losses, uniforms, choices)
    return choices
