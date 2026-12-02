"""Compile the sequential choice kernel using a system C compiler."""
import os
from pathlib import Path
import shlex
import subprocess
import sys


root = Path(__file__).resolve().parents[1]
source = root / "src/neuromarket/models/kernel.c"
if sys.platform == "darwin":
    flags = ["-dynamiclib"]
    output = source.with_name("libchoice.dylib")
elif sys.platform.startswith("linux"):
    flags = ["-shared", "-fPIC"]
    output = source.with_name("libchoice.so")
else:
    raise SystemExit("Use Linux, macOS, or WSL for the C kernel.")
compiler = shlex.split(os.environ.get("CC", "cc"))
subprocess.run([*compiler, "-std=c11", "-O3", "-Wall", "-Wextra", *flags,
                str(source), "-o", str(output), "-lm"], check=True)
print(output)
