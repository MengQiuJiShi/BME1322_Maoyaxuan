"""Compare fold-local feature representations and audit selection with nested CV."""

import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, RobustScaler, SplineTransformer, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from evaluation import PRACTICE

OUT = Path(__file__).resolve().parent / "Preprocessing_Results"
DATA = PRACTICE / "assignment4-data"
CONT = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CAT = ["cp", "restecg", "slope", "thal"]
OTHER = ["sex", "fbs", "exang", "ca"]
MODES = ("course", "continuous", "robust", "onehot", "onehot_robust",
         "onehot_count", "quadratic_continuous", "spline3", "spline5", "interactions")
RIDGE = np.geomspace(0.02, 600, 29)
LASSO = np.geomspace(0.0003, 0.3, 25)


def processor(mode):
    if mode == "tree":
        return SimpleImputer(strategy="median")
    if mode == "course":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    steps = [SimpleImputer(strategy="median")]
    if mode in ("spline3", "spline5"):
        steps.append(SplineTransformer(n_knots=int(mode[-1]), degree=2, knots="quantile",
                                       include_bias=False))
    if mode == "quadratic_continuous":
        steps.extend([StandardScaler(), PolynomialFeatures(2, include_bias=False)])
    scale = RobustScaler if "robust" in mode else StandardScaler
    steps.append(scale())
    if mode in ("continuous", "robust"):
        return ColumnTransformer([("continuous", make_pipeline(*steps), CONT)],
                                 remainder=SimpleImputer(strategy="median"))
    categorical = CAT + (["ca"] if mode == "onehot_count" else [])
    result = ColumnTransformer([
        ("continuous", make_pipeline(*steps), CONT),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                      OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical),
        ("other", SimpleImputer(strategy="median"), [key for key in OTHER if key not in categorical]),
    ])
    if mode == "interactions":
        return make_pipeline(result, PolynomialFeatures(2, interaction_only=True, include_bias=False),
                             StandardScaler())
    return result


def model(kind, parameter):
    if kind == "ridge":
        return Ridge(alpha=parameter)
    if kind == "lasso":
        return Lasso(alpha=parameter, max_iter=250000, tol=1e-5)
    return DecisionTreeRegressor(max_depth=int(parameter), random_state=42)


def splits_for(folds):
    return [(np.sort(np.concatenate([other for j, other in enumerate(folds) if j != i])), test)
            for i, test in enumerate(folds)]


def metrics(y, p):
    error = y - p
    mse = np.mean(error**2)
    return float(1 - mse / np.var(y)), float(np.mean(abs(error))), float(mse)


def summarize(test_results):
    r2, mae, mse = np.mean(test_results, axis=0)
    return dict(r2=r2, mae=mae, rmse=np.sqrt(mse))


def transform(X, y, splits, mode):
    transformed = []
    for train, test in splits:
        p = processor(mode)
        transformed.append((p.fit_transform(X.iloc[train]), y[train],
                            p.transform(X.iloc[test]), y[test], test))
    return transformed


def config_groups():
    for mode in MODES:
        yield mode, [("ridge", p) for p in sorted(set([1, 20, *RIDGE]))] + [
            ("lasso", p) for p in sorted(set([0.01, *LASSO]))]
    yield "tree", [("tree", depth) for depth in range(1, 13)]


def scan(X, y, splits):
    rows = []
    for mode, candidates in config_groups():
        folds = transform(X, y, splits, mode)
        for kind, parameter in candidates:
            raw, clipped = [], []
            for X_train, y_train, X_test, y_test, _ in folds:
                prediction = model(kind, parameter).fit(X_train, y_train).predict(X_test)
                raw.append(metrics(y_test, prediction))
                clipped.append(metrics(y_test, np.clip(prediction, 0, 4)))
            for clip, results in ((False, raw), (True, clipped)):
                rows.append(dict(mode=mode, model=kind, parameter=parameter, clip=clip,
                                 **summarize(results)))
    return pd.DataFrame(rows).sort_values(["r2", "mae"], ascending=[False, True], kind="stable")


def predict_config(X, y, train, test, row):
    X_train, y_train, X_test, _, _ = transform(X, y, [(train, test)], row["mode"])[0]
    prediction = model(row["model"], row["parameter"]).fit(X_train, y_train).predict(X_test)
    return np.clip(prediction, 0, 4) if row["clip"] else prediction


@threadpool_limits.wrap(limits=1)
def main():
    OUT.mkdir(exist_ok=True)
    data = pd.read_csv(DATA / "heart_cleveland.csv")
    X, y = data.drop(columns="num"), data["num"].to_numpy()
    spec = json.loads((DATA / "splits.json").read_text(encoding="utf-8"))["cleveland"]
    folds = [np.array(fold) for fold in spec["folds"]]
    assert np.array_equal(np.sort(np.concatenate(folds)), np.arange(len(y)))
    splits = splits_for(folds)
    sweep = scan(X, y, splits)
    sweep.to_csv(OUT / "sweep.csv", index=False)
    sweep.groupby(["mode", "model"], sort=False).head(1).to_csv(OUT / "best_by_method.csv", index=False)
    best = sweep.iloc[0]
    base = dict(mode="course", model="ridge", parameter=1, clip=False)
    forecasts, selections, comparison = [], [], []
    for number, (train, test) in enumerate(splits, 1):
        inner = splits_for([fold for i, fold in enumerate(folds, 1) if i != number])
        selected = scan(X, y, inner).iloc[0]
        variants = {"course_ridge": base, "fixed_fold_best": best, "nested_selected": selected}
        for name, config in variants.items():
            prediction = predict_config(X, y, train, test, config)
            forecasts.extend(dict(method=name, fold=number, row_id=int(i), num=int(y[i]),
                                  prediction=float(p)) for i, p in zip(test, prediction))
        r2, mae, mse = metrics(y[test], prediction)
        selections.append(dict(fold=number, **{k: selected[k] for k in ("mode", "model", "parameter", "clip")},
                               r2=r2, mae=mae, rmse=np.sqrt(mse)))
        print(f"outer fold {number}: {selected['mode']} {selected['model']}, R²={r2:.4f}", flush=True)
    pred = pd.DataFrame(forecasts).sort_values(["method", "row_id"])
    pred.to_csv(OUT / "predictions.csv", index=False)
    pd.DataFrame(selections).to_csv(OUT / "nested_selection.csv", index=False)
    for name, group in pred.groupby("method", sort=False):
        assert group["row_id"].tolist() == list(range(len(y)))
        scores = [metrics(fold["num"].to_numpy(), fold["prediction"].to_numpy())
                  for _, fold in group.groupby("fold")]
        comparison.append(dict(method=name, **summarize(scores)))
    scores = pd.DataFrame(comparison)
    scores.to_csv(OUT / "comparison.csv", index=False)
    lines = ["# 回归预处理搜索", "",
             f"在课程固定五折比较 {len(sweep)} 个配置。含数值或独热编码、稳健缩放、"
             "低自由度样条、二次项和交互，以及将预测限制在标签范围 [0,4] 的选项。",
             "", "按平均 R² 选参，MAE 用作并列时的第二指标。"
             "嵌套复核在每个外层训练集的四个其余课程折上重新选参，外层测试折不参与该次选择。",
             "", f"固定五折最佳配置为 {best['mode']} / {best['model']}，"
             f"参数 {best['parameter']:.6g}，裁剪={best['clip']}。", "",
             "| 评估 | R² | MAE | RMSE |", "| --- | --- | --- | --- |"]
    names = {"course_ridge": "课程岭回归", "fixed_fold_best": "固定五折搜索最佳",
             "nested_selected": "嵌套选参外层成绩"}
    lines.extend(f"| {names[r.method]} | {r.r2:.6f} | {r.mae:.6f} | {r.rmse:.6f} |"
                 for r in scores.itertuples())
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        main()
