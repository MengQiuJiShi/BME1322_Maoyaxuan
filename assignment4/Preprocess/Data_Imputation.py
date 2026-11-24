"""Fill each fold's missing features with medians learned from that fold's training rows."""

from pathlib import Path

import pandas as pd

PREPROCESS = Path(__file__).resolve().parent
DATASET = PREPROCESS.parent / "Dataset"
IMPUTED = DATASET / "Imputed"
TASKS = ("Test_A", "Test_B")
METADATA = ["row_id", "num"]


def read_fold(directory):
    train = pd.read_csv(directory / "train.csv")
    test = pd.read_csv(directory / "test.csv")
    if not train.columns.equals(test.columns):
        raise ValueError(f"Train and test columns differ in {directory}")
    return train, test


def write_fold(directory, train, test):
    directory.mkdir(parents=True, exist_ok=True)
    train.to_csv(directory / "train.csv", index=False)
    test.to_csv(directory / "test.csv", index=False)


def main():
    for task in TASKS:
        for fold in range(1, 6):
            relative = Path(task) / f"Fold_{fold}"
            train, test = read_fold(DATASET / relative)
            features = train.columns.drop(METADATA)
            medians = train[features].median()
            if medians.isna().any():
                raise ValueError(f"No training median for: {medians.index[medians.isna()].tolist()}")
            filled_counts = {}
            for name, frame in (("train", train), ("test", test)):
                filled_counts[name] = int(frame[features].isna().sum().sum())
                frame[features] = frame[features].fillna(medians)
            write_fold(IMPUTED / relative, train, test)
            print(relative, filled_counts)


if __name__ == "__main__":
    main()
