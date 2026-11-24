"""Run the RBF SVM and sweep C and gamma."""

from itertools import product
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from evaluation import C_VALUES, GAMMAS, run

RBF_C_VALUES = (*C_VALUES, 0.05, 0.15, 0.3, 0.5, 3, 20, 40)
RBF_GAMMAS = (*GAMMAS, 0.002, 0.004, 0.012, 0.025, 0.04, 0.075, 0.2)

if __name__ == "__main__":
    run("rbf", HERE / "Results", extra_candidates=product(RBF_C_VALUES, RBF_GAMMAS))
