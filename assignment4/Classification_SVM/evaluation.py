"""Train SVMs on the prepared folds and score held-out patients."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score,
)
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PRACTICE = Path(__file__).resolve().parents[1]
DATA = PRACTICE / "Dataset" / "Normalized" / "Test_A"
C_VALUES = (0.03, 0.1, 0.2, 0.4, 0.6, 0.8, 1, 1.5, 2, 4, 7, 10, 100)
GAMMAS = ("scale", 0.001, 0.003, 0.005, 0.007, 0.01, 0.015, 0.02, 0.03, 0.05,
          0.1, 1, 10)


def load_folds(course_preprocessing=False):
    path = PRACTICE / "assignment4-data" / "splits.json"
    spec = json.loads(path.read_text(encoding="utf-8"))["cleveland"]
    all_ids = set(range(spec["n"]))
    assert sorted(i for fold in spec["folds"] for i in fold) == sorted(all_ids)
    folds = []
    if course_preprocessing:
        source = pd.read_csv(path.with_name("heart_cleveland.csv"))
        source["num"] = (source["num"] > 0).astype(int)
        assert len(source) == spec["n"]
        source.index.name = "row_id"
    for number, test_ids in enumerate(spec["folds"], start=1):
        if course_preprocessing:
            train = source.iloc[sorted(all_ids - set(test_ids))]
            test = source.iloc[sorted(test_ids)]
        else:
            folder = DATA / f"Fold_{number}"
            train = pd.read_csv(folder / "train.csv").set_index("row_id")
            test = pd.read_csv(folder / "test.csv").set_index("row_id")
        assert train.index.tolist() == sorted(all_ids - set(test_ids))
        assert test.index.tolist() == sorted(test_ids)
        assert train.columns.equals(test.columns) and len(train.columns) == 14
        if not course_preprocessing:
            assert not train.isna().any().any() and not test.isna().any().any()
        folds.append((number, train, test))
    return folds


def evaluate(folds, kernel, c, gamma, course_preprocessing=False):
    metrics, predictions = [], []
    for number, train, test in folds:
        y_train, y_test = train["num"], test["num"]
        X_train, X_test = train.drop(columns="num"), test.drop(columns="num")
        model = SVC(kernel=kernel, C=c, gamma=gamma)
        if course_preprocessing:
            model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        score = model.decision_function(X_test)
        p, r, f, _ = precision_recall_fscore_support(y_test, pred, labels=[0, 1], zero_division=0)
        metrics.append(dict(
            fold=number, accuracy=accuracy_score(y_test, pred),
            precision=p[1], recall=r[1], f1=f[1], auc=roc_auc_score(y_test, score),
            precision_negative=p[0], specificity=r[0], f1_negative=f[0],
            train_auc=roc_auc_score(y_train, model.decision_function(X_train)),
        ))
        predictions.append(pd.DataFrame({
            "row_id": test.index, "fold": number, "num": y_test.to_numpy(),
            "predicted": pred, "decision_score": score,
        }))
    return pd.DataFrame(metrics), pd.concat(predictions, ignore_index=True)


def run(kernel, output, selection="auc", extra_candidates=(), course_preprocessing=False):
    folds = load_folds(course_preprocessing)
    candidates = [(1, "scale")]
    candidates += [(c, gamma) for c in C_VALUES
                   for gamma in (GAMMAS if kernel == "rbf" else ("scale",))
                   if (c, gamma) != (1, "scale")]
    candidates = list(dict.fromkeys([*candidates, *extra_candidates]))
    summaries, details, predictions = [], [], {}
    for c, gamma in candidates:
        metrics, pred = evaluate(folds, kernel, c, gamma, course_preprocessing)
        summary = metrics.drop(columns="fold").mean().to_dict()
        summaries.append({"C": c, "gamma": gamma, **summary,
                          "auc_gap": summary["train_auc"] - summary["auc"]})
        details.append(metrics.assign(C=c, gamma=gamma))
        predictions[c, gamma] = pred.sort_values("row_id")
    summary = pd.DataFrame(summaries)
    ranking = ["auc"] if selection == "auc" else [selection, "auc"]
    best = summary.sort_values(ranking, ascending=False, kind="stable").iloc[0]
    best_auc = summary.loc[summary["auc"].idxmax()]
    fixed = summary.iloc[0]
    output.mkdir(exist_ok=True)
    summary.to_csv(output / "sweep.csv", index=False)
    pd.concat(details, ignore_index=True).to_csv(output / "fold_metrics.csv", index=False)
    for label, row in (("fixed", fixed), ("best", best), ("best_auc", best_auc)):
        pred = predictions[row["C"], row["gamma"]]
        assert np.array_equal(pred["row_id"].to_numpy(), np.arange(303))
        pred.to_csv(output / f"{label}_predictions.csv", index=False)
    pred = predictions[best["C"], best["gamma"]]
    pd.DataFrame(confusion_matrix(pred["num"], pred["predicted"], labels=[0, 1]),
                 index=["actual_0", "actual_1"], columns=["pred_0", "pred_1"]).to_csv(
                     output / "best_confusion_matrix.csv")
    lines = [
        f"# {kernel.upper()} SVM", "",
        ("使用课程原始 CSV 和 splits.json。每折在训练集内拟合中位数填补，"
         "再对全部 13 列特征做标准化。" if course_preprocessing else
         "使用 Dataset/Normalized/Test_A 中的课程固定五折。仅五个连续特征已标准化。"),
        "以 num 为标签，输入排除 row_id。AUC 用 decision_function 计算，再按折平均。",
        f"扫描 {len(summary)} 组。按同一五折的平均 {selection} 选参，同分时比较 AUC。",
        "准确率使用 SVC 默认决策阈值。结果用于调参，独立测试表现尚未验证。", "",
        "| 配置 | C | gamma | Accuracy | Precision | Recall | F1 | 验证 AUC | 训练 AUC |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    summary_rows = [("固定", fixed), ("扫描最佳", best)]
    if selection != "auc":
        summary_rows.append(("AUC 最佳", best_auc))
    for label, row in summary_rows:
        values = " | ".join(f"{row[key]:.6f}" for key in
                            ("accuracy", "precision", "recall", "f1", "auc", "train_auc"))
        gamma = row["gamma"] if kernel == "rbf" else "—"
        lines.append(f"| {label} | {row['C']:g} | {gamma} | {values} |")
    lines.extend(["", f"最佳参数相对固定参数的平均 {selection} 差值为 "
                       f"{best[selection] - fixed[selection]:+.6f}。"])
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
