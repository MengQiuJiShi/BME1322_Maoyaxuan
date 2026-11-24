"""Run the linear SVM and sweep C."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from evaluation import run

if __name__ == "__main__":
    run("linear", HERE / "Results")
