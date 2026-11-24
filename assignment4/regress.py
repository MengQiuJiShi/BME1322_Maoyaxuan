"""Run the regression and structured-severity experiments."""

from workflow import run


def main():
    for script in (
        "Regression_Tree/train_tree.py",
        "Ridge_Regression/train_ridge.py",
        "Lasso_Regression/train_lasso.py",
        "preprocessing_search.py",
        "structured_targets.py",
    ):
        run(f"Regression_Model/{script}")


if __name__ == "__main__":
    main()
