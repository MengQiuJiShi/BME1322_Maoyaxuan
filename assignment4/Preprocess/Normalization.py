"""Standardize only the continuous features using each fold's training statistics."""

from pathlib import Path

from sklearn.preprocessing import StandardScaler

from Data_Imputation import DATASET, IMPUTED, TASKS, read_fold, write_fold

NORMALIZED = DATASET / "Normalized"
CONTINUOUS = ["age", "trestbps", "chol", "thalach", "oldpeak"]


def main():
    for task in TASKS:
        for fold in range(1, 6):
            relative = Path(task) / f"Fold_{fold}"
            train, test = read_fold(IMPUTED / relative)
            if train.isna().any().any() or test.isna().any().any():
                raise ValueError(f"Run Data_Imputation.py before standardizing {relative}")
            scaler = StandardScaler()
            train[CONTINUOUS] = scaler.fit_transform(train[CONTINUOUS])
            test[CONTINUOUS] = scaler.transform(test[CONTINUOUS])
            write_fold(NORMALIZED / relative, train, test)
            print(relative, ", ".join(CONTINUOUS))


if __name__ == "__main__":
    main()
