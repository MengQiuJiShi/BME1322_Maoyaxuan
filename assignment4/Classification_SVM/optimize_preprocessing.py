"""Compare fold-local preprocessing and refine SVM hyperparameters for accuracy."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "assignment4-data"
OUTPUT = HERE / "Optimization_Results"
CONTINUOUS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
BINARY = ["sex", "fbs", "exang"]
CATEGORICAL = ["cp", "restecg", "slope", "thal"]
MODES = ("standard_continuous", "standard_all", "minmax_continuous",
         "robust_continuous", "onehot_standard", "onehot_robust", "imputation_only")
RANKING = ["accuracy", "auc", "recall"]


def preprocess(mode):
    median = SimpleImputer(strategy="median")
    if mode == "imputation_only":
        return median
    if mode == "standard_all":
        return make_pipeline(median, StandardScaler())
    if mode.startswith("onehot_"):
        scaler = StandardScaler() if mode == "onehot_standard" else RobustScaler()
        return ColumnTransformer([
            ("continuous", make_pipeline(SimpleImputer(strategy="median"), scaler), CONTINUOUS),
            ("binary_and_count", SimpleImputer(strategy="most_frequent"), BINARY + ["ca"]),
            ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                          OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
             CATEGORICAL),
        ])
    scaler = {"standard_continuous": StandardScaler,
              "minmax_continuous": MinMaxScaler,
              "robust_continuous": RobustScaler}[mode]
    return ColumnTransformer([
        ("continuous", make_pipeline(median, scaler()), CONTINUOUS),
    ], remainder=SimpleImputer(strategy="median"))


def load():
    frame = pd.read_csv(DATA / "heart_cleveland.csv")
    specs = json.loads((DATA / "splits.json").read_text(encoding="utf-8"))["cleveland"]
    ids = np.arange(specs["n"])
    assert len(frame) == len(ids)
    assert np.array_equal(np.sort(np.concatenate(specs["folds"])), ids)
    splits = [(np.setdiff1d(ids, test), np.array(test)) for test in specs["folds"]]
    return frame.drop(columns="num"), (frame["num"].to_numpy() > 0).astype(int), splits


def prepare(X, y, splits, mode):
    folds = []
    for train, test in splits:
        processor = preprocess(mode)
        X_train = processor.fit_transform(X.iloc[train])
        X_test = processor.transform(X.iloc[test])
        folds.append((X_train, y[train], X_test, y[test], test))
    return folds


def measure(folds, kernel, c, gamma, predict=False, class_weight=None):
    rows, predictions = [], []
    for fold, (X_train, y_train, X_test, y_test, ids) in enumerate(folds, 1):
        model = SVC(kernel=kernel, C=c, gamma=gamma, class_weight=class_weight).fit(X_train, y_train)
        score = model.decision_function(X_test)
        chosen = score > 0
        if np.any(score == 0):
            chosen = model.predict(X_test).astype(bool)
        positive = y_test == 1
        tp = np.count_nonzero(positive & chosen)
        fp = np.count_nonzero(~positive & chosen)
        fn = np.count_nonzero(positive & ~chosen)
        tn = len(ids) - tp - fp - fn
        rows.append(dict(fold=fold, accuracy=(tp + tn) / len(ids),
                         precision=tp / (tp + fp) if tp + fp else 0.0,
                         recall=tp / (tp + fn), specificity=tn / (tn + fp),
                         f1=2 * tp / (2 * tp + fp + fn), auc=roc_auc_score(y_test, score)))
        if predict:
            predictions.append(pd.DataFrame(dict(row_id=ids, fold=fold, num=y_test,
                                                 predicted=chosen.astype(int), decision_score=score)))
    metrics = {key: float(np.mean([row[key] for row in rows])) for key in rows[0] if key != "fold"}
    return metrics, rows, predictions


def initial(mode, kernel):
    if kernel == "linear":
        values = [0.005, 0.01, 0.02, 0.035, 0.05, 0.07, 0.09, 0.1, 0.15, 0.22,
                  0.35, 0.5, 0.75, 1, 1.5, 2, 3]
        if mode != "imputation_only":
            values.extend([5, 8, 12, 25, 50, 100])
        return [(c, "scale") for c in values]
    values = (0.1, 0.25, 0.5, 0.8, 1, 1.2, 1.5, 2, 3, 5, 8, 12, 20, 40, 80, 160)
    gammas = ("scale", 0.001, 0.0025, 0.005, 0.009, 0.015, 0.023, 0.03, 0.038,
              0.047, 0.06, 0.08, 0.12, 0.2, 0.35, 0.6)
    if mode == "imputation_only":
        gammas = ("scale", 0.000001, 0.000003, 0.000007, 0.000015, 0.00003, 0.00006,
                  0.0001, 0.0002, 0.0004, 0.0008, 0.0015, 0.003, 0.006)
    return [(c, gamma) for c in values for gamma in gammas]


def rank(rows):
    return sorted(rows, key=lambda row: tuple(row[k] for k in RANKING), reverse=True)


def refine(mode, kernel, rows):
    seeds = rank(rows)
    if kernel == "linear":
        return [(round(seed["C"] * float(multiplier), 10), "scale")
                for seed in seeds[:4] for multiplier in np.linspace(0.67, 1.40, 25)
                if mode != "imputation_only" or seed["C"] * multiplier <= 3]
    centers = []
    for row in seeds:
        c, g = row["C"], row["gamma"]
        if any((g == old_g == "scale" or
                (g != "scale" and old_g != "scale" and abs(np.log(g / old_g)) < 0.3))
               and abs(np.log(c / old_c)) < 0.3 for old_c, old_g in centers):
            continue
        centers.append((c, g))
        if len(centers) == 4:
            break
    return [(round(c * float(cm), 10), "scale" if gamma == "scale" else round(gamma * float(gm), 10))
            for c, gamma in centers for cm in np.linspace(0.72, 1.30, 9)
            for gm in ([1] if gamma == "scale" else np.linspace(0.72, 1.30, 9))]


def search(mode, kernel, folds):
    rows, details, seen = [], [], set()
    for stage in ("coarse", "refined"):
        candidates = initial(mode, kernel) if stage == "coarse" else refine(mode, kernel, rows)
        for c, gamma in candidates:
            if (c, gamma) in seen:
                continue
            seen.add((c, gamma))
            metrics, fold_rows, _ = measure(folds, kernel, c, gamma)
            params = dict(preprocessing=mode, kernel=kernel, stage=stage, C=c, gamma=gamma)
            rows.append({**params, **metrics})
            details.extend({**params, **row} for row in fold_rows)
    return rows, details


@threadpool_limits.wrap(limits=1)
def main():
    X, y, splits = load()
    OUTPUT.mkdir(exist_ok=True)
    rows, details, model_bests = [], [], []
    folds_by_mode = {}
    for mode in MODES:
        start = perf_counter()
        folds = prepare(X, y, splits, mode)
        folds_by_mode[mode] = folds
        for kernel in ("linear", "rbf"):
            result, fold_result = search(mode, kernel, folds)
            rows.extend(result)
            details.extend(fold_result)
            best = rank(result)[0]
            model_bests.append(best)
            print(f"{mode} {kernel}: {len(result)} candidates, best "
                  f"{best['accuracy']:.6f}, C={best['C']}, gamma={best['gamma']}", flush=True)
        print(f"{mode}: {perf_counter() - start:.1f} s", flush=True)
    ranked = rank(rows)
    pd.DataFrame(ranked).to_csv(OUTPUT / "sweep.csv", index=False)
    pd.DataFrame(details).to_csv(OUTPUT / "fold_metrics.csv", index=False)
    pd.DataFrame(rank(model_bests)).to_csv(OUTPUT / "best_by_preprocessing_and_kernel.csv", index=False)
    best = ranked[0]
    metrics, _, predictions = measure(folds_by_mode[best["preprocessing"]], best["kernel"],
                                     best["C"], best["gamma"], predict=True)
    pred = pd.concat(predictions).sort_values("row_id")
    assert np.array_equal(pred["row_id"].to_numpy(), np.arange(len(y)))
    assert abs(metrics["accuracy"] - best["accuracy"]) <= 1e-12
    pred.to_csv(OUTPUT / "best_predictions.csv", index=False)
    pd.crosstab(pred["num"], pred["predicted"]).to_csv(OUTPUT / "best_confusion_matrix.csv")
    lines = [
        "# 分类准确率优化", "",
        f"七种预处理共评估 {len(rows)} 组配置。按五折平均准确率排序，同分时比较 AUC 和召回率。",
        "每折分别用训练样本拟合填补、缩放与编码。决策阈值使用 SVC 默认值。"
        "五折同时用于搜索与评分。", "",
        "| 预处理 | 核 | C | gamma | Accuracy | AUC | Recall | F1 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rank(model_bests):
        scores = " | ".join(f"{row[k]:.6f}" for k in ("accuracy", "auc", "recall", "f1"))
        lines.append(f"| {row['preprocessing']} | {row['kernel']} | {row['C']} | {row['gamma']} | {scores} |")
    (OUTPUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Total {len(rows)} candidates; best {best}", flush=True)


if __name__ == "__main__":
    main()
