"""Refine hyperparameters around high-accuracy regions of the original grid."""

from pathlib import Path

import numpy as np

from evaluation import run

HERE = Path(__file__).resolve().parent


def grid(start, end, count):
    return [round(float(value), 6) for value in np.linspace(start, end, count)]


def linear_candidates():
    return [(c, "scale") for c in [
        *grid(0.02, 0.25, 47), *grid(0.25, 1.25, 21), *grid(1.25, 3, 8),
    ]]


def rbf_candidates():
    regions = [
        # High-accuracy region near C=1–2 with moderate gamma.
        (grid(0.6, 3.0, 25), ["scale", *grid(0.02, 0.06, 21)]),
        # Similar rankings at larger C and smaller gamma.
        ([3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 30], grid(0.003, 0.018, 16)),
        ([40, 60, 80, 100, 130, 160, 220, 320], grid(0.0005, 0.0045, 9)),
    ]
    return [(c, gamma) for cs, gammas in regions for c in cs for gamma in gammas]


if __name__ == "__main__":
    run("linear", HERE / "Linear_Kernel" / "Accuracy_Results",
        selection="accuracy", extra_candidates=linear_candidates())
    run("rbf", HERE / "RBF_Kernel" / "Accuracy_Results",
        selection="accuracy", extra_candidates=rbf_candidates())
