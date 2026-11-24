"""Test feature-block weighting and validate its selection on outer folds."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from threadpoolctl import threadpool_limits

from expand_search import THRESHOLDS, evaluate
from optimize_preprocessing import BINARY, CATEGORICAL, CONTINUOUS, load, prepare

OUT = Path(__file__).resolve().parent / "Weighted_Preprocessing"
GROUPS = list(product(("standard", "robust"), (0.5, 0.75, 1.0, 1.5, 2.0), (0.65, 1.0, 1.5)))
CS_LINEAR = (0.008, 0.014, 0.023, 0.035, 0.065, 0.12, 0.25, 0.5)
CS_RBF = (0.125, 0.18, 0.234375, 0.32, 0.5, 0.8, 1.2, 2.5, 6)
GAMMAS = (0.005, 0.01, 0.018, 0.025, 0.0303, 0.03308, 0.04, 0.06, 0.1)


def blocks(X, y, splits, scale):
    scaler = RobustScaler if scale == "robust" else StandardScaler
    output = []
    slices = []
    for train, test in splits:
        p = ColumnTransformer([
            ("continuous", make_pipeline(SimpleImputer(strategy="median"), scaler()), CONTINUOUS),
            ("binary_and_count", SimpleImputer(strategy="most_frequent"), BINARY + ["ca"]),
            ("category", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                       OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
             CATEGORICAL),
        ])
        output.append((p.fit_transform(X.iloc[train]), y[train], p.transform(X.iloc[test]), y[test], test))
        slices.append(p.output_indices_)
    return output, slices


def reweight(source, positions, category_weight, count_weight):
    output = []
    for (X_train, y_train, X_test, y_test, test), position in zip(source, positions):
        weights = np.ones(X_train.shape[1])
        weights[position["category"]] = category_weight
        weights[position["binary_and_count"].stop - 1] = count_weight
        output.append((X_train * weights, y_train, X_test * weights, y_test, test))
    return output


def configs(full):
    if full:
        return [*(("linear", c, "scale", w) for c, w in product(CS_LINEAR, (0.8, 1.0, 1.15))),
                *(("rbf", c, g, w) for c, g, w in product(CS_RBF, GAMMAS, (0.85, 1.0, 1.07))),
                ("linear", 0.0229741, "scale", 0.7),
                ("rbf", 0.1804688, 0.0330802238, 1.07)]
    return [*(("linear", c, "scale", 1.0) for c in CS_LINEAR[1::2]),
            *(("rbf", c, g, 1.0) for c, g in product(CS_RBF[1::2], GAMMAS[2::2]))]


def search(X, y, splits, full):
    groups = GROUPS if full else [g for g in GROUPS if g[1] in (0.75, 1, 1.5) and g[2] in (1, 1.5)]
    prepared = {scale: blocks(X, y, splits, scale) for scale in ("standard", "robust")}
    rows = []
    for scale, categorical, ca in groups:
        folds = reweight(*prepared[scale], categorical, ca)
        for kernel, c, gamma, positive in configs(full):
            metrics, _ = evaluate(folds, kernel, c, gamma, positive)
            rows.append(dict(scale=scale, categorical_weight=categorical, ca_weight=ca,
                             kernel=kernel, C=c, gamma=gamma, positive_weight=positive,
                             **{f"{tag}_{k}": v for tag, item in metrics.items() for k, v in item.items()}))
    return pd.DataFrame(rows)


def choose(table, tag):
    return table.sort_values([f"{tag}_accuracy", f"{tag}_auc"], ascending=False, kind="stable").iloc[0]


def predictions(folds, row, tag):
    _, stored = evaluate(folds, row["kernel"], row["C"], row["gamma"], row["positive_weight"],
                         predictions=True)
    index = int(np.flatnonzero(THRESHOLDS == row[f"{tag}_threshold"])[0])
    return [pd.DataFrame(dict(fold=fold, row_id=ids, num=y, score=scores,
                              prediction=choices[:, index].astype(int)))
            for fold, ids, y, scores, choices in stored]


def predict_config(X, y, splits, row, tag):
    raw, slices = blocks(X, y, splits, row["scale"])
    folds = reweight(raw, slices, row["categorical_weight"], row["ca_weight"])
    return predictions(folds, row, tag)


def summarize(frame):
    rows = []
    for _, fold in frame.groupby("fold"):
        truth, pred = fold["num"], fold["prediction"]
        rows.append((np.mean(truth == pred), roc_auc_score(truth, fold["score"]),
                     pred[truth == 1].mean()))
    return np.mean(rows, axis=0)


@threadpool_limits.wrap(limits=1)
def main():
    OUT.mkdir(exist_ok=True)
    X, y, splits = load()
    sweep = search(X, y, splits, full=True)
    sweep.to_csv(OUT / "sweep.csv", index=False)
    frames = {}
    winners = {}
    for tag in ("default", "tuned"):
        winners[tag] = choose(sweep, tag)
        frames[tag] = predict_config(X, y, splits, winners[tag], tag)
    nested, selections, baseline = [], [], []
    for outer, (train, test) in enumerate(splits, 1):
        inner = [(np.setdiff1d(train, val), val) for i, (_, val) in enumerate(splits, 1) if i != outer]
        assert all(not np.intersect1d(test, part).size for split in inner for part in split)
        selected = choose(search(X, y, inner, full=False), "default")
        nested.extend(frame.assign(fold=outer) for frame in predict_config(
            X, y, [(train, test)], selected, "default"))
        conf = dict(kernel="linear", C=1, gamma="scale", positive_weight=1, default_threshold=0)
        baseline.extend(frame.assign(fold=outer) for frame in predictions(
            prepare(X, y, [(train, test)], "standard_all"), conf, "default"))
        selections.append(dict(outer_fold=outer, **selected.to_dict()))
        print("Outer fold", outer, selected["scale"], selected["kernel"], flush=True)
    frames.update(nested=nested, course_linear=baseline)
    pd.DataFrame(selections).to_csv(OUT / "nested_selection.csv", index=False)
    pd.DataFrame(winners).T.to_csv(OUT / "winners.csv")
    lines = ["# 分类特征分组加权", "",
             f"固定五折评估 {len(sweep)} 个配置。比较类别独热列与 ca 的缩放因子，"
             "以及连续量的 Z-score 或稳健缩放。各折预处理仅拟合训练数据。", "",
             "嵌套结果在每个外层训练集上独立搜索固定的小网格，使用默认阈值。"
             "候选范围参考过历史实验，结果仍属于本数据集的回顾性验证。", "",
             "| 设置 | Accuracy | AUC | Recall |", "| --- | --- | --- | --- |"]
    for tag, parts in frames.items():
        detail = pd.concat(parts).sort_values("row_id")
        assert detail["row_id"].tolist() == list(range(len(y)))
        detail.to_csv(OUT / f"{tag}_predictions.csv", index=False)
        accuracy, auc, recall = summarize(detail)
        lines.append(f"| {tag} | {accuracy:.6f} | {auc:.6f} | {recall:.6f} |")
    for tag, row in winners.items():
        lines.append(f"\n{tag} 最佳：{row['scale']}，类别列权重 {row['categorical_weight']}，"
                     f"ca 权重 {row['ca_weight']}，{row['kernel']}，C={row['C']}，gamma={row['gamma']}，"
                     f"正类权重 {row['positive_weight']}，阈值 {row[f'{tag}_threshold']}。")
    report = "\n".join(lines) + "\n"
    (OUT / "summary.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
