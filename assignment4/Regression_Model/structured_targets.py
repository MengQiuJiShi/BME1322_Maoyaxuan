"""Compare bounded ordinal and two-part Ridge targets against direct Ridge."""

import json
from itertools import product

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from preprocessing_search import DATA, OUT, metrics, splits_for, summarize, transform

OUTPUT = OUT.parent / "Structured_Target_Results"
MODES = ("course", "onehot", "onehot_robust", "spline3")
ALPHAS = (0.3, 1, 3, 7, 15, 25, 45, 80)
CONFIGS = [
    *((kind, alpha, alpha) for kind in ("direct", "ordinal") for alpha in ALPHAS),
    *(("two_part", presence, severity) for presence, severity in product(ALPHAS, repeat=2)),
]


def predict(kind, alpha, severity_alpha, X_train, y_train, X_test):
    ridge = Ridge(alpha=alpha)
    if kind == "direct":
        return np.clip(ridge.fit(X_train, y_train).predict(X_test), 0, 4)
    if kind == "ordinal":
        tails = (y_train[:, None] >= np.arange(1, 5)).astype(float)
        components = ridge.fit(X_train, tails).predict(X_test)
        return np.clip(components, 0, 1).sum(axis=1)
    positive = y_train > 0
    presence = np.clip(ridge.fit(X_train, positive.astype(float)).predict(X_test), 0, 1)
    severity = Ridge(alpha=severity_alpha).fit(X_train[positive], y_train[positive]).predict(X_test)
    return presence * np.clip(severity, 1, 4)


def scan(X, y, splits):
    rows = []
    for mode in MODES:
        folds = transform(X, y, splits, mode)
        for kind, alpha, severity_alpha in CONFIGS:
            scores = [metrics(y_test, predict(kind, alpha, severity_alpha, X_train, y_train, X_test))
                      for X_train, y_train, X_test, y_test, _ in folds]
            rows.append(dict(mode=mode, kind=kind, alpha=alpha, severity_alpha=severity_alpha,
                             **summarize(scores)))
    return pd.DataFrame(rows).sort_values(["r2", "mae"], ascending=[False, True], kind="stable")


@threadpool_limits.wrap(limits=1)
def main():
    OUTPUT.mkdir(exist_ok=True)
    frame = pd.read_csv(DATA / "heart_cleveland.csv")
    X, y = frame.drop(columns="num"), frame["num"].to_numpy()
    folds = [np.array(fold) for fold in json.loads((DATA / "splits.json").read_text(
        encoding="utf-8"))["cleveland"]["folds"]]
    assert np.array_equal(np.sort(np.concatenate(folds)), np.arange(len(y)))
    fixed = scan(X, y, splits_for(folds))
    fixed.to_csv(OUTPUT / "sweep.csv", index=False)
    best = fixed.groupby("kind", sort=False).head(1)
    best.to_csv(OUTPUT / "best_by_target.csv", index=False)
    rows, forecasts = [], []
    for i, (train, test) in enumerate(splits_for(folds)):
        inner = splits_for([fold for j, fold in enumerate(folds) if j != i])
        selected = scan(X, y, inner).groupby("kind", sort=False).head(1)
        for row in selected.itertuples():
            X_train, y_train, X_test, y_test, ids = transform(X, y, [(train, test)], row.mode)[0]
            predicted = predict(row.kind, row.alpha, row.severity_alpha, X_train, y_train, X_test)
            score = summarize([metrics(y_test, predicted)])
            rows.append(dict(fold=i + 1, kind=row.kind, mode=row.mode, alpha=row.alpha,
                             severity_alpha=row.severity_alpha, **score))
            forecasts.extend(dict(fold=i+1, kind=row.kind, row_id=int(identifier),
                                  num=int(label), prediction=float(value))
                             for identifier, label, value in zip(ids, y_test, predicted))
    nested = pd.DataFrame(rows)
    nested.to_csv(OUTPUT / "nested_selection.csv", index=False)
    pred = pd.DataFrame(forecasts).sort_values(["kind", "row_id"])
    assert all(g["row_id"].tolist() == list(range(len(y))) for _, g in pred.groupby("kind"))
    pred.to_csv(OUTPUT / "nested_predictions.csv", index=False)
    aggregate = nested.assign(mse=nested["rmse"]**2).groupby("kind")[["r2", "mae", "mse"]].mean()
    aggregate["rmse"] = np.sqrt(aggregate.pop("mse"))
    aggregate.to_csv(OUTPUT / "nested_summary.csv")
    lines = ["# 严重度目标的结构化对照", "",
             "直接回归将预测限制在 0–4。累积回归用岭回归拟合四个等级阈值的指示量，"
             "将分量分别限制为 0–1 后求和。两阶段回归用是否阳性的预测乘以阳性患者的分级预测。",
             "每种方式独立在内层选预处理和惩罚强度，再在外层测试折比较。",
             "", "| 项目 | 固定五折最高 R² | 嵌套 R² | 嵌套 MAE | 嵌套 RMSE |",
             "| --- | --- | --- | --- | --- |"]
    for row in best.itertuples():
        val = aggregate.loc[row.kind]
        lines.append(f"| {row.kind} | {row.r2:.6f} | {val.r2:.6f} | {val.mae:.6f} | {val.rmse:.6f} |")
    (OUTPUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
