"""Fixed-fold regression evaluation for Practice/Test_B."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
PRACTICE = ROOT.parent
METRICS = ["r2", "mae", "rmse"]


def load_folds(dataset):
    folder = PRACTICE / "Dataset" / dataset / "Test_B"
    source = PRACTICE / "assignment4-data"
    spec = json.loads((source / "splits.json").read_text(encoding="utf-8"))["cleveland"]
    labels = pd.read_csv(source / "heart_cleveland.csv")["num"].to_numpy()
    ids = set(range(spec["n"]))
    assert len(labels) == len(ids)
    assert sorted(i for fold in spec["folds"] for i in fold) == sorted(ids)
    folds = []
    for number, test_ids in enumerate(spec["folds"], start=1):
        subsets = []
        for split, expected in (("train", ids - set(test_ids)), ("test", set(test_ids))):
            frame = pd.read_csv(folder / f"Fold_{number}" / f"{split}.csv").set_index("row_id")
            assert frame.index.tolist() == sorted(expected)
            assert frame.shape[1] == 14 and not frame.isna().any().any()
            assert np.array_equal(frame["num"], labels[frame.index])
            subsets.extend([frame.drop(columns="num"), frame["num"]])
        folds.append((number, *subsets))
    return folds


def evaluate(folds, new_model):
    rows, outputs, fits = [], [], []
    for number, X_train, y_train, X_test, y_test in folds:
        model = new_model(X_train, y_train)
        model.fit(X_train, y_train)
        prediction = model.predict(X_test)
        rows.append(dict(fold=number, r2=r2_score(y_test, prediction),
                         mae=mean_absolute_error(y_test, prediction),
                         rmse=np.sqrt(mean_squared_error(y_test, prediction))))
        outputs.append(pd.DataFrame(dict(row_id=X_test.index, fold=number,
                                         num=y_test.to_numpy(), prediction=prediction)))
        fits.append(model)
    detail = pd.DataFrame(rows)
    summary = detail[METRICS].mean().to_dict()
    summary["rmse"] = float(np.sqrt((detail["rmse"] ** 2).mean()))
    predictions = pd.concat(outputs, ignore_index=True).sort_values("row_id")
    assert np.array_equal(predictions["row_id"], np.arange(len(predictions)))
    return summary, detail, predictions, fits


def reference(folds):
    return evaluate(folds, lambda X, y: DummyRegressor(strategy="mean"))[0]


def write_summary(output, title, note, comparison, extra=()):
    lines = [
        f"# {title}", "", note, "",
        "使用课程固定五折。R² 和 MAE 为逐折均值，RMSE 为逐折 MSE 均值的平方根。"
        "按平均 R² 选参，结果来自调参所用的固定五折。", "",
        "| 配置 | R² | MAE | RMSE |", "| --- | --- | --- | --- |",
    ]
    for name, metrics in comparison:
        values = " | ".join(f"{metrics[key]:.6f}" for key in METRICS)
        lines.append(f"| {name} | {values} |")
    if extra:
        lines.extend(["", *extra])
    summary = "\n".join(lines) + "\n"
    (output / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
