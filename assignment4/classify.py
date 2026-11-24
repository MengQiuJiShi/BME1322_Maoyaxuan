"""Run the classification experiments through their existing training scripts."""

from workflow import run


def main():
    for script in (
        "Linear_Kernel/train_linear.py",
        "RBF_Kernel/train_rbf.py",
        "accuracy_search.py",
        "baseline_search.py",
        "optimize_preprocessing.py",
        "expand_search.py",
        "preprocessing_ablation.py",
        "weighted_preprocessing.py",
        "nested_preprocessing_comparison.py",
    ):
        run(f"Classification_SVM/{script}")


if __name__ == "__main__":
    main()
