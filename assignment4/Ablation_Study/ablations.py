"""Reproduce four matched Assignment 4 ablations and freeze the chosen settings."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PRACTICE = HERE.parent
sys.path.insert(0, str(PRACTICE / "Regression_Model"))
sys.path.insert(0, str(PRACTICE / "Classification_SVM"))

from optimize_preprocessing import BINARY, CATEGORICAL, CONTINUOUS, load, measure
from preprocessing_search import metrics, model, summarize
from structured_targets import predict as predict_structured

OUTPUT = HERE / "Results"
REG = PRACTICE / "Regression_Model"
SVM = PRACTICE / "Classification_SVM"


def selected():
    cls = pd.read_csv(SVM / "Weighted_Preprocessing" / "sweep.csv")
    cls = cls.sort_values(["default_accuracy", "default_auc"], ascending=False, kind="stable")
    clf = cls.groupby("kernel", sort=False).head(1).set_index("kernel")
    reg = pd.read_csv(REG / "Preprocessing_Results" / "best_by_method.csv")
    ridge = reg.loc[reg["model"] == "ridge"].iloc[0]
    lasso = reg.loc[reg["model"] == "lasso"].iloc[0]
    ordinal = pd.read_csv(REG / "Structured_Target_Results" / "best_by_target.csv").query(
        "kind == 'ordinal'").iloc[0]
    return clf, ridge, lasso, ordinal


def representation(X, scale, categorical_weight=1, count_weight=1, quadratic=False,
                   count_imputation="most_frequent"):
    continuous_steps = [SimpleImputer(strategy="median")]
    if scale == "robust":
        continuous_steps.append(RobustScaler())
    elif scale == "standard":
        continuous_steps.append(StandardScaler())
    category = [c for c in CATEGORICAL if c in X]
    groups = [
        ("continuous", make_pipeline(*continuous_steps), CONTINUOUS),
        ("binary", SimpleImputer(strategy="most_frequent"), BINARY),
        ("category", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                   OneHotEncoder(handle_unknown="ignore", sparse_output=False)), category),
    ]
    if "ca" in X:
        groups.append(("count", SimpleImputer(strategy=count_imputation), ["ca"]))
    weights = {"category": categorical_weight}
    if "ca" in X:
        weights["count"] = count_weight
    preprocessor = ColumnTransformer(groups, transformer_weights=weights)
    if quadratic:
        return make_pipeline(preprocessor, PolynomialFeatures(2, include_bias=False), StandardScaler())
    return preprocessor


def folds_with(X, y, splits, create):
    result = []
    for train, test in splits:
        pipeline = create()
        result.append((pipeline.fit_transform(X.iloc[train]), y[train],
                       pipeline.transform(X.iloc[test]), y[test], test))
    return result


def classify(folds, kernel, c, gamma, weight):
    gamma = gamma if gamma in ("scale", "auto") else float(gamma)
    class_weight = None if weight == 1 else {0: 1.0, 1: weight}
    summary, detail, _ = measure(folds, kernel, c, gamma, class_weight=class_weight)
    return summary, detail


def regress(folds, predictor):
    scores = [metrics(y_test, predictor(X_train, y_train, X_test))
              for X_train, y_train, X_test, y_test, _ in folds]
    summary = summarize(scores)
    detail = [dict(fold=i, **summarize([score])) for i, score in enumerate(scores, 1)]
    return summary, detail


def with_regressor(row):
    def predict(X_train, y_train, X_test):
        prediction = model(row["model"], row["parameter"]).fit(X_train, y_train).predict(X_test)
        return np.clip(prediction, 0, 4) if row["clip"] else prediction
    return predict


def save(name, rows, detail):
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT / f"{name}.csv", index=False)
    pd.DataFrame(detail).to_csv(OUTPUT / f"{name}_folds.csv", index=False)
    return frame


def add(rows, details, meta, outcome):
    summary, fold_rows = outcome
    rows.append({**meta, **summary})
    details.extend({**meta, **row} for row in fold_rows)


def remove_features(X, num, splits, clf, ridge, lasso, ordinal):
    rows, details = [], []
    binary = (num > 0).astype(int)
    for tag, frame in (("all", X), ("drop_ca_thal", X.drop(columns=["ca", "thal"]))):
        for kernel, row in clf.iterrows():
            folds = folds_with(frame, binary, splits, lambda: representation(
                frame, row["scale"], row["categorical_weight"], row["ca_weight"]))
            add(rows, details, dict(features=tag, model=kernel),
                classify(folds, kernel, row["C"], row["gamma"], row["positive_weight"]))
        tree_folds = folds_with(frame, num, splits, lambda: SimpleImputer(strategy="median"))
        add(rows, details, dict(features=tag, model="tree"), regress(
            tree_folds, with_regressor(dict(model="tree", parameter=3, clip=False))))
        linear_folds = folds_with(frame, num, splits, lambda: representation(
            frame, "robust", count_imputation="median"))
        for row in (ridge, lasso):
            assert row["mode"] == "onehot_robust"
            add(rows, details, dict(features=tag, model=row["model"]),
                regress(linear_folds, with_regressor(row)))
        assert ordinal["mode"] == "onehot_robust"
        add(rows, details, dict(features=tag, model="ordinal"),
            regress(linear_folds, lambda a, b, c: predict_structured(
                "ordinal", ordinal["alpha"], ordinal["severity_alpha"], a, b, c)))
    return save("01_feature_removal", rows, details)


def scaling_contrast(X, num, splits, clf):
    rows, details = [], []
    binary = (num > 0).astype(int)
    for kernel, row in clf.iterrows():
        for scale in ("none", "standard", "robust"):
            folds = folds_with(X, binary, splits, lambda: representation(
                X, scale, row["categorical_weight"], row["ca_weight"]))
            values = sorted({0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 1, 2, 5, 10, row["C"]})
            for c in values:
                add(rows, details, dict(kernel=kernel, scale=scale, C=c, gamma=row["gamma"]),
                    classify(folds, kernel, c, row["gamma"], row["positive_weight"]))
        print(f"Scaling contrast complete: {kernel}", flush=True)
    return save("02_svm_scaling", rows, details)


def split_contrast(X, num, splits):
    rows = []
    tree = make_pipeline(SimpleImputer(strategy="median"),
                         DecisionTreeRegressor(max_depth=3, random_state=42))
    for seed in range(10):
        train, test = train_test_split(np.arange(len(num)), test_size=0.2, random_state=seed)
        prediction = tree.fit(X.iloc[train], num[train]).predict(X.iloc[test])
        rows.append(dict(seed=seed, n_test=len(test), **summarize([metrics(num[test], prediction)])))
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT / "03_random_splits.csv", index=False)
    fixed_folds = folds_with(X, num, splits, lambda: SimpleImputer(strategy="median"))
    fixed, detail = regress(fixed_folds, with_regressor(dict(model="tree", parameter=3, clip=False)))
    pd.DataFrame(detail).to_csv(OUTPUT / "03_fixed_folds.csv", index=False)
    aggregate = dict(min_r2=table.r2.min(), max_r2=table.r2.max(), std_r2=table.r2.std(ddof=0),
                     fixed_r2=fixed["r2"])
    pd.DataFrame([aggregate]).to_csv(OUTPUT / "03_split_summary.csv", index=False)
    return aggregate


def capacity_contrast(X, num, splits, ridge):
    rows, details = [], []
    for mode in ("linear", "quadratic"):
        folds = folds_with(X, num, splits, lambda: representation(
            X, "robust", quadratic=mode == "quadratic", count_imputation="median"))
        # Evaluate both arms over the same grid, including the frozen direct-Ridge alpha.
        for alpha in sorted({0.1, 1, 3, 7, 15, 30, 60, 100, 200, 400, 800, 1600, ridge["parameter"]}):
            def predictor(a, b, c):
                return np.clip(Ridge(alpha=alpha).fit(a, b).predict(c), 0, 4)
            add(rows, details, dict(mode=mode, alpha=alpha, dimensions=folds[0][0].shape[1]),
                regress(folds, predictor))
    return save("04_ridge_capacity", rows, details)


def write_parameters(clf, ridge, lasso, ordinal):
    rows = []
    for kernel, row in clf.iterrows():
        rows.append(dict(model=f"SVM {kernel}", preprocessing=f"onehot + {row['scale']}",
                         C=row["C"], gamma=row["gamma"], threshold=0,
                         positive_weight=row["positive_weight"], category_scale=row["categorical_weight"],
                         ca_scale=row["ca_weight"], selection="fixed-fold default-threshold accuracy"))
    for row in (ridge, lasso):
        rows.append(dict(model=row["model"], preprocessing=row["mode"], alpha=row["parameter"],
                         clip_0_4=row["clip"], selection="fixed-fold R²"))
    rows.append(dict(model="ordinal ridge", preprocessing=ordinal["mode"], alpha=ordinal["alpha"],
                     clip_0_4=True, selection="fixed-fold R²"))
    rows.append(dict(model="tree", preprocessing="median only", max_depth=3, random_state=42,
                     selection="fixed-fold R²"))
    rows.append(dict(model="tree post-pruning comparison", preprocessing="median only",
                     path_position=0.925, random_state=42, selection="fixed-fold R²"))
    pd.DataFrame(rows).to_csv(OUTPUT / "selected_parameters.csv", index=False)
    return rows


@threadpool_limits.wrap(limits=1)
def main():
    OUTPUT.mkdir(exist_ok=True)
    X, _, splits = load()
    num = pd.read_csv(PRACTICE / "assignment4-data" / "heart_cleveland.csv")["num"].to_numpy()
    clf, ridge, lasso, ordinal = selected()
    write_parameters(clf, ridge, lasso, ordinal)
    features = remove_features(X, num, splits, clf, ridge, lasso, ordinal)
    scaling = scaling_contrast(X, num, splits, clf)
    partition = split_contrast(X, num, splits)
    capacity = capacity_contrast(X, num, splits, ridge)

    lines = ["# 最佳配置与四项消融", "",
             "分类冻结同一固定五折中默认阈值准确率最高的配置，并用 AUC 打破并列。"
             "回归按平均 R² 选参。直接岭回归是作业主线，累积分级岭回归作为扩展。",
             "固定配置来自重新使用过的五折，嵌套复核结果另见前期实验。", "",
             "所有预处理参数只通过该折的训练数据得到。R²、MAE、准确率与 AUC 按折平均，"
             "RMSE 先平均 MSE 再开方。", "",
             "## 1. 移除 ca 和 thal", "",
             "| 模型 | 指标 | 完整 | 移除后 | 差值 |", "| --- | --- | --- | --- | --- |"]
    for name, group in features.groupby("model", sort=False):
        a, b = group.set_index("features").loc[["all", "drop_ca_thal"]].to_dict("records")
        for metric in (("accuracy", "auc", "recall") if name in clf.index else ("r2", "mae", "rmse")):
            lines.append(f"| {name} | {metric} | {a[metric]:.6f} | {b[metric]:.6f} | {b[metric]-a[metric]:+.6f} |")
    lines.extend(["", "这一对照只删两列，保留模型参数和其余特征规则。ca 与造影相关，"
                  "thal 来自额外检查，删列成绩更贴近无法取得这两项检查结果的场景。", "",
                  "## 2. 改变连续量缩放", "",
                  "各核保持类别编码、特征权重和 gamma，分别重扫 C。按 AUC 选 C，"
                  "同时列出这组参数的准确率。", "",
                  "| 核 | 缩放 | 最优 C | AUC | Accuracy |", "| --- | --- | --- | --- | --- |"])
    for _, group in scaling.groupby(["kernel", "scale"], sort=False):
        row = group.sort_values(["auc", "accuracy"], ascending=False).iloc[0]
        lines.append(f"| {row.kernel} | {row.scale} | {row.C:g} | {row.auc:.6f} | {row.accuracy:.6f} |")
    lines.extend(["", "SVM 的距离和正则化会受尺度改变影响。树依靠单列的排序与候选切分，"
                  "连续特征乘同一正比例因子不会改变样本排序。", "",
                  "## 3. 随机 80/20 与固定五折", "",
                  f"深度 3 回归树的十次单划分 R² 范围为 {partition['min_r2']:.6f} 到 "
                  f"{partition['max_r2']:.6f}，总体标准差 {partition['std_r2']:.6f}，"
                  f"固定五折为 {partition['fixed_r2']:.6f}。", "",
                  "## 4. 岭回归的二次特征", "",
                  "先折内处理原特征，再用二次展开生成平方项及交互项，展开后再折内标准化。"
                  "线性和二次模型都限制预测到 0–4，并在同一 alpha 网格内按 R² 选参。", "",
                  "| 表示 | 特征数 | 最优 alpha | R² | MAE | RMSE |",
                  "| --- | --- | --- | --- | --- | --- |"])
    for mode, group in capacity.groupby("mode", sort=False):
        row = group.loc[group.r2.idxmax()]
        lines.append(f"| {mode} | {row.dimensions} | {row.alpha:g} | {row.r2:.6f} | {row.mae:.6f} | {row.rmse:.6f} |")
    summary = "\n".join(lines) + "\n"
    (OUTPUT / "summary.md").write_text(summary, encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
