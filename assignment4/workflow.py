"""Shared paths and subprocess runner for Assignment 4."""

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"


def run(relative_path):
    print(f"Running {relative_path}", flush=True)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    subprocess.run([sys.executable, "-u", str(ROOT / relative_path)],
                   cwd=ROOT, env=env, check=True)
