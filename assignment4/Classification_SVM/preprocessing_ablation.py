"""Isolate category encoding and continuous scaling in a matched 2×2 experiment."""

from itertools import product

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from threadpoolctl import threadpool_limits

from optimize_preprocessing import BINARY, CATEGORICAL, CONTINUOUS, HERE, load, measure

OUTPUT = HERE / "Preprocessing_2x2"
ENCODINGS = ("numeric", "onehot")
SCALERS = {"zscore": StandardScaler, "robust": RobustScaler}
CONFIG = ["kernel", "C", "gamma"]
CELLS = ["encoding", "scaling"]


def prepare(X, y, splits, encoding, scaler):
    folds = []
    for train, test in splits:
        # Preserve the same filled values in both encoding arms, including missing thal.
        category_steps = [SimpleImputer(strategy="most_frequent")]
        if encoding == "onehot":
            category_steps.append(OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        processor = ColumnTransformer([
            ("continuous", make_pipeline(SimpleImputer(strategy="median"), scaler()), CONTINUOUS),
            ("binary_and_count", SimpleImputer(strategy="median"), BINARY + ["ca"]),
            ("categorical", make_pipeline(*category_steps), CATEGORICAL),
        ])
        X_train = processor.fit_transform(X.iloc[train])
        X_test = processor.transform(X.iloc[test])
        folds.append((X_train, y[train], X_test, y[test], test))
    return folds


def configs():
    linear_c = (0.005, 0.008, 0.01, 0.0128, 0.014, 0.018, 0.023, 0.03, 0.05, 0.07,
                0.09, 0.1, 0.15, 0.25, 0.5, 0.75, 1, 1.5, 2, 4, 8, 20, 100)
    rbf_c = (0.035, 0.07, 0.1, 0.15, 0.18, 0.2, 0.234375, 0.26, 0.3, 0.4, 0.5,
             0.6, 0.634, 0.8, 1, 1.2, 1.5, 2, 3, 5, 8, 12, 20, 40, 80, 160)
    gamma = (0.001, 0.0025, 0.003, 0.005, 0.008, 0.012, 0.015, 0.0184125,
             0.021, 0.025, 0.028, 0.0303, 0.033, 0.038, 0.045, 0.055, 0.07, 0.1, 0.2, 0.4, "scale")
    return [*(("linear", c, "scale") for c in linear_c),
            *(("rbf", c, g) for c, g in product(rbf_c, gamma))]


def contrasts(sweep):
    rows = []
    for kernel, frame in sweep.groupby("kernel"):
        for metric in ("accuracy", "auc", "recall"):
            pivot = frame.pivot(index=["C", "gamma"], columns=CELLS, values=metric)
            a, b = pivot["numeric", "zscore"], pivot["onehot", "zscore"]
            c, d = pivot["numeric", "robust"], pivot["onehot", "robust"]
            effects = {
                "onehot_under_zscore": b-a, "onehot_under_robust": d-c,
                "robust_under_numeric": c-a, "robust_under_onehot": d-b,
                "interaction": (d-c)-(b-a),
            }
            for contrast, values in effects.items():
                rows.append(dict(kernel=kernel, metric=metric, contrast=contrast, n=len(values),
                                 mean_delta=values.mean(), median_delta=values.median(),
                                 fraction_positive=(values > 1e-12).mean()))
    return pd.DataFrame(rows)


@threadpool_limits.wrap(limits=1)
def main():
    OUTPUT.mkdir(exist_ok=True)
    X, y, splits = load()
    points = configs()
    rows, detail, cached = [], [], {}
    for encoding, scaling in product(ENCODINGS, SCALERS):
        folds = prepare(X, y, splits, encoding, SCALERS[scaling])
        cached[encoding, scaling] = folds
        for kernel, c, gamma in points:
            metrics, fold_rows, _ = measure(folds, kernel, c, gamma)
            metadata = dict(encoding=encoding, scaling=scaling, kernel=kernel, C=c, gamma=gamma)
            rows.append({**metadata, **metrics})
            detail.extend({**metadata, **row} for row in fold_rows)
        print(f"{encoding} + {scaling}: completed {len(points)} settings", flush=True)

    sweep = pd.DataFrame(rows)
    pd.DataFrame(detail).to_csv(OUTPUT / "fold_metrics.csv", index=False)
    sweep.to_csv(OUTPUT / "sweep.csv", index=False)
    effects = contrasts(sweep)
    effects.to_csv(OUTPUT / "matched_contrasts.csv", index=False)
    best = sweep.sort_values(["accuracy", "auc", "recall"], ascending=False, kind="stable")
    best = best.groupby([*CELLS, "kernel"], sort=False).head(1)
    best.to_csv(OUTPUT / "best_by_cell_and_kernel.csv", index=False)

    # Export a direct four-way comparison at the exact same C and gamma.
    champion = best.iloc[0]
    mask = np.logical_and.reduce([sweep[key] == champion[key] for key in CONFIG])
    matched = sweep.loc[mask]
    assert len(matched) == 4
    matched.to_csv(OUTPUT / "matched_at_winner.csv", index=False)
    folds = cached[champion["encoding"], champion["scaling"]]
    metrics, _, predictions = measure(folds, *(champion[key] for key in CONFIG), predict=True)
    assert abs(metrics["accuracy"] - champion["accuracy"]) < 1e-12
    pred = pd.concat(predictions).sort_values("row_id")
    assert np.array_equal(pred["row_id"], np.arange(len(y)))
    pred.to_csv(OUTPUT / "best_predictions.csv", index=False)
    lines = [
        "# 预处理 2×2 对照", "",
        "类别列为 cp、restecg、slope 和 thal。分类编码与连续尺度是两个试验因素。",
        "四组共用填补规则：类别列用训练折众数，其他列用训练折中位数。"
        "每折独立拟合预处理，且统一使用原始类别权重和 SVC 默认阈值。",
        f"每组 {len(points)} 套相同的核和参数，使用课程固定五折。"
        "按五折准确率选参，同分时比较 AUC 和召回率。",
        "重用同一五折选参和评分，最优值用于探索。", "",
        "| 编码 | 缩放 | 核 | C | gamma | Accuracy | Recall | AUC |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in best.itertuples():
        lines.append(f"| {row.encoding} | {row.scaling} | {row.kernel} | {row.C:g} | {row.gamma} | "
                     f"{row.accuracy:.6f} | {row.recall:.6f} | {row.auc:.6f} |")
    lines.extend(["", "matched_at_winner.csv 给出全局最佳参数下的四路比较。"
                  "matched_contrasts.csv 报告同参数的成对差值及交互项，均值依赖本次网格。"])
    (OUTPUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(best.to_string(index=False))
    print(matched.to_string(index=False))


if __name__ == "__main__":
    main()
