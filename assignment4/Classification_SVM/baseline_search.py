"""Apply the broad SVM grid to the instructor's preprocessing pipeline."""

from accuracy_search import HERE, linear_candidates, rbf_candidates
from evaluation import run


if __name__ == "__main__":
    output = HERE.parent / "Baseline" / "Result" / "Test_A"
    run("linear", output / "Linear_Broad_Sweep", selection="accuracy",
        extra_candidates=linear_candidates(), course_preprocessing=True)
    run("rbf", output / "RBF_Broad_Sweep", selection="accuracy",
        extra_candidates=rbf_candidates(), course_preprocessing=True)
