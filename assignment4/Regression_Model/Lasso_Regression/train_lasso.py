"""Run the Lasso regression sweep."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from regularized import run

if __name__ == "__main__":
    run("Lasso", HERE / "Results")
