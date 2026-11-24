"""Regenerate the cross-task evidence used by discussion question 3."""

import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_score, recall_score, roc_auc_score, f1_score, accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor

from workflow import ROOT, TABLES

sys.path.insert(0, str(ROOT / "Classification_SVM"))
from optimize_preprocessing import load
from weighted_preprocessing import predict_config


def summarize(frame):
    rows = []
    for _, fold in frame.groupby("fold"):
        y, pred = fold["num"], fold["prediction"]
        for label in (0, 1):
            rows.append(dict(label=label, accuracy=accuracy_score(y, pred),
                             precision=precision_score(y, pred, pos_label=label, zero_division=0),
                             recall=recall_score(y, pred, pos_label=label, zero_division=0),
                             f1=f1_score(y, pred, pos_label=label, zero_division=0),
                             auc=roc_auc_score(y == label, fold["score"] if label else -fold["score"])))
    return pd.DataFrame(rows).groupby("label").mean()


def main():
    X, y, splits = load()
    params = pd.read_csv(ROOT / "Ablation_Study/Results/selected_parameters.csv")
    candidates = params.loc[params["model"].str.startswith("SVM ")]
    results, per_class, matrices = [], [], []
    for row in candidates.to_dict("records"):
        row.update(kernel=row["model"].split()[1], scale=row["preprocessing"].split()[-1],
                   categorical_weight=row["category_scale"], ca_weight=row["ca_scale"],
                   default_threshold=row["threshold"])
        if row["gamma"] not in ("scale", "auto"):
            row["gamma"] = float(row["gamma"])
        frame = pd.concat(predict_config(X, y, splits, row, "default"))
        assert sorted(frame["row_id"]) == list(range(len(y)))
        detail = summarize(frame)
        results.append(dict(model=f"SVM {row['kernel']}", threshold=0, **detail.loc[1].to_dict()))
        per_class.append(detail.assign(model=f"SVM {row['kernel']}").reset_index())
        matrix = pd.crosstab(frame["num"], frame["prediction"]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        matrices.append(matrix.rename_axis("actual").rename(columns={0: "pred_0", 1: "pred_1"})
                        .assign(model=f"SVM {row['kernel']}").reset_index())

    regression = pd.read_csv(ROOT / "Regression_Model/Preprocessing_Results/predictions.csv")
    scores = regression.loc[regression["method"] == "fixed_fold_best"].rename(columns={"prediction": "score"})
    scores = scores.assign(num=(scores["num"] > 0).astype(int))
    for threshold in (0.3, 0.5, 0.7, 1.0):
        frame = scores.assign(prediction=(scores["score"] >= threshold).astype(int))
        results.append(dict(model="Direct Ridge as classifier", threshold=threshold,
                            **summarize(frame).loc[1].to_dict()))
    majority = []
    for fold, (train, test) in enumerate(splits, 1):
        label = int(y[train].mean() > 0.5)
        majority.append(pd.DataFrame(dict(fold=fold, num=y[test], prediction=label, score=label)))
    results.append(dict(model="Training majority class", threshold=None,
                        **summarize(pd.concat(majority)).loc[1].to_dict()))
    pd.DataFrame(results).to_csv(TABLES / "regression_as_classifier.csv", index=False)
    pd.concat(per_class).to_csv(TABLES / "classification_per_class.csv", index=False)
    pd.concat(matrices).to_csv(TABLES / "classification_confusion.csv", index=False)
    auc_audit()
    tree_error_comparison(X, splits)


def auc_audit():
    rows = []
    for folder in ("Linear_Broad_Sweep", "RBF_Broad_Sweep"):
        path = ROOT / "Baseline" / "Result" / "Test_A" / folder / "fixed_predictions.csv"
        predictions = pd.read_csv(path)
        for fold, frame in predictions.groupby("fold"):
            rows.append(dict(kernel=folder.split("_")[0], fold=fold,
                             continuous_auc=roc_auc_score(frame["num"], frame["decision_score"]),
                             hard_label_auc=roc_auc_score(frame["num"], frame["predicted"])))
    pd.DataFrame(rows).to_csv(TABLES / "auc_score_check.csv", index=False)


def tree_error_comparison(X, splits):
    raw = pd.read_csv(ROOT / "assignment4-data/heart_cleveland.csv")
    y = raw["num"].to_numpy()
    rows = []
    for depth in (3, 4):
        residuals = []
        for train, test in splits:
            tree = make_pipeline(SimpleImputer(strategy="median"),
                                 DecisionTreeRegressor(max_depth=depth, random_state=42))
            prediction = tree.fit(X.iloc[train], y[train]).predict(X.iloc[test])
            residuals.extend(y[test] - prediction)
        error = np.abs(residuals)
        large = error > 1
        rows.append(dict(max_depth=depth, errors_over_one=int(large.sum()),
                         large_absolute_error_share=error[large].sum() / error.sum(),
                         large_squared_error_share=(error[large]**2).sum() / (error**2).sum(),
                         largest_absolute_error=error.max()))
    pd.DataFrame(rows).to_csv(TABLES / "tree_r2_mae_error_check.csv", index=False)


if __name__ == "__main__":
    main()
