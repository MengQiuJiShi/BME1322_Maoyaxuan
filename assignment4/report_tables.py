"""Refresh the generated Markdown tables while preserving report prose."""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from workflow import ROOT, TABLES

sys.path.insert(0, str(ROOT / "Regression_Model"))
from preprocessing_search import processor, splits_for


def markdown(frame):
    def cell(value):
        if pd.isna(value):
            return "—"
        if isinstance(value, (float, np.floating)):
            return f"{value:.6g}"
        return str(value).replace("|", "\\|")
    rows = [tuple(frame.columns), ["---"] * len(frame.columns), *frame.itertuples(index=False, name=None)]
    return "\n".join("| " + " | ".join(map(cell, row)) + " |" for row in rows)


def main_table(source, metrics, labels):
    rows = []
    for _, r in source.iterrows():
        def pack(prefix):
            vals = [r.get(prefix + m) for m in metrics]
            if all(pd.isna(v) for v in vals):
                return "—"
            return " / ".join(f"{v:.4f}" for v in vals)
        rows.append([labels.get(r.model, r.model), pack("course_"), pack("")])
    return pd.DataFrame(rows, columns=["模型", "基线（固定超参）", "我的最优（扫描后）"])


@threadpool_limits.wrap(limits=1)
def main():
    def data(name):
        return pd.read_csv(TABLES / f"{name}.csv")

    reg = ROOT / "Regression_Model"
    cls = ROOT / "Classification_SVM"
    raw = pd.read_csv(ROOT / "assignment4-data/heart_cleveland.csv")
    spec = json.loads((ROOT / "assignment4-data/splits.json").read_text(encoding="utf-8"))["cleveland"]
    splits = splits_for([np.array(fold) for fold in spec["folds"]])
    X, y = raw.drop(columns="num"), raw["num"].to_numpy()
    optimum = data("selected_parameters").query("model == 'ridge'").iloc[0]
    coef, course_coef = [], []
    for train, _ in splits:
        prep = processor(optimum.preprocessing)
        fitted = prep.fit_transform(X.iloc[train])
        for alpha in (0, optimum.alpha, 600):
            if alpha == 0:
                # Full indicator blocks and an intercept make the OLS coefficients non-unique.
                values = np.linalg.lstsq(fitted - fitted.mean(axis=0), y[train] - y[train].mean(),
                                         rcond=1e-12)[0]
            else:
                values = Ridge(alpha=alpha, solver="svd").fit(fitted, y[train]).coef_
            coef.append(pd.Series(values, index=prep.get_feature_names_out(), name=f"{alpha:.6g}"))
        fitted_course = processor("course").fit_transform(X.iloc[train])
        for alpha in (0, 1, 10):
            values = Ridge(alpha=alpha, solver="svd").fit(fitted_course, y[train]).coef_
            course_coef.append(pd.Series(values, index=X.columns, name=f"alpha={alpha}"))
    coefficients = pd.DataFrame(coef).groupby(level=0, sort=False).mean().T.reset_index(names="特征")
    coefficients["特征"] = coefficients["特征"].str.split("__", n=1).str[-1]
    coefficients.columns = ["特征", *(f"alpha={col}" for col in coefficients.columns[1:])]
    coefficients.to_csv(TABLES / "selected_ridge_coefficients.csv", index=False)
    course_coefficients = pd.DataFrame(course_coef).groupby(level=0, sort=False).mean().T.reset_index(names="特征")
    course_coefficients.to_csv(TABLES / "course_ridge_coefficients.csv", index=False)
    tree = pd.read_csv(reg / "Regression_Tree/Results/sweep.csv", keep_default_na=False)
    tree = tree[tree.parameter.isin(["3", "4", "None", "0.925"])]
    coarse = pd.read_csv(cls / "RBF_Kernel/Results/sweep.csv")
    rbf = coarse[(coarse.C == 10) & coarse.gamma.isin(["0.01", "0.1", "1", "10"])]
    linear = pd.read_csv(cls / "Linear_Kernel/Results/sweep.csv")
    rbf_slice = coarse[coarse.gamma == "0.01"]
    shared = linear[["C", "train_auc", "auc"]].merge(
        rbf_slice[["C", "train_auc", "auc"]], on="C", suffixes=("_linear", "_rbf"),
        validate="one_to_one")
    shared = shared.loc[shared.C.isin([0.1, 1, 2, 10, 100])].sort_values("C").copy()
    shared["gap_linear"] = shared.train_auc_linear - shared.auc_linear
    shared["gap_rbf"] = shared.train_auc_rbf - shared.auc_rbf
    shared = shared[["C", "train_auc_linear", "auc_linear", "gap_linear",
                     "train_auc_rbf", "auc_rbf", "gap_rbf"]].set_axis(
        ["C", "线性训练 AUC", "线性验证 AUC", "线性差距",
         "RBF 训练 AUC", "RBF 验证 AUC", "RBF 差距"], axis=1)
    shared.to_csv(TABLES / "c_sensitivity.csv", index=False)
    ablation = data("feature_ablation")
    changes = []
    for name, group in ablation.groupby("model", sort=False):
        key = "auc" if name in ("rbf", "linear") else "r2"
        a, b = group.set_index("features").loc[["all", "drop_ca_thal"], key]
        changes.append([name, key, a, b, b-a])
    scaling = data("svm_scaling").sort_values(["auc", "accuracy"], ascending=False)
    capacity = data("ridge_capacity").sort_values("r2", ascending=False)
    regularization = []
    for label, folder in (("岭回归", "Ridge_Regression"), ("Lasso", "Lasso_Regression")):
        scan = pd.read_csv(reg / folder / "Results/sweep.csv")
        best = scan.loc[scan.r2.idxmax()]
        for name, result in (("无惩罚", scan.loc[scan.alpha == 0].iloc[0]),
                             ("R² 最优", best), ("最强惩罚", scan.loc[scan.alpha.idxmax()])):
            regularization.append([label, name, *result[["alpha", "r2", "mae", "rmse",
                                                        "avg_zero_coefficients"]]])
    regularization = pd.DataFrame(regularization,
                                  columns=["模型", "配置", "alpha", "R²", "MAE", "RMSE", "平均零系数数"])
    lasso_coefficients = pd.read_csv(reg / "Lasso_Regression/Results/coefficient_comparison.csv")
    lasso_coefficients.columns = ["特征", "alpha=0", "alpha=0.01", "alpha=2", "最优参数下置零折数"]
    regression_results = data("regression_main")
    regression_table = main_table(
        regression_results, ["r2", "mae", "rmse"],
        {"tree": "预剪枝回归树", "ridge": "岭回归", "lasso": "Lasso",
         "ordinal": "累积分级岭回归", "Training mean": "训练折均值参考线"})
    reference_r2 = regression_results.loc[regression_results.model == "Training mean", "r2"].item()
    regression_table["相对训练均值的 R² 提升"] = [
        "—" if row.model == "Training mean" else f"{row.r2 - reference_r2:+.4f}"
        for row in regression_results.itertuples()
    ]
    regression_table["相对 R²=0 的提升"] = [
        "—" if row.model == "Training mean" else f"{row.r2:+.4f}"
        for row in regression_results.itertuples()
    ]
    sections = {
        "audit": data("baseline_reproducibility").drop(columns="task"),
        "ranges": data("data_ranges"),
        "distribution": raw["num"].value_counts().sort_index().rename_axis("num").reset_index(name="人数"),
        "classification": main_table(data("classification_main"),
                                     ["accuracy", "precision", "recall", "f1", "auc"],
                                     {"Training majority class": "训练折多数类参考线"}),
        "regression": regression_table,
        "per_class": data("classification_per_class"),
        "confusion": data("classification_confusion").query("model == 'SVM rbf'").drop(columns="model"),
        "auc_check": data("auc_score_check").groupby("kernel")[["continuous_auc", "hard_label_auc"]].mean().reset_index(),
        "rbf": rbf[["gamma", "train_auc", "auc"]],
        "c_sensitivity": shared.round(4),
        "tree": tree[["parameter", "r2", "mae", "rmse", "depth", "leaves", "median_leaf_samples"]],
        "coefficients": coefficients.round(6),
        "regularization_comparison": regularization,
        "lasso_coefficients": lasso_coefficients.round(6),
        "course_coefficients": course_coefficients.round(6),
        "errors": data("tree_r2_mae_error_check"),
        "feature": pd.DataFrame(changes, columns=["模型", "指标", "完整特征", "去掉两列", "差值"]),
        "scaling": scaling.groupby(["kernel", "scale"], sort=False).head(1)[["kernel", "scale", "C", "auc", "accuracy"]],
        "split": data("split_summary"),
        "capacity": capacity.groupby("mode", sort=False).head(1)[["mode", "dimensions", "alpha", "r2", "mae", "rmse"]],
        "cross_task": data("regression_as_classifier").query("model != 'Training majority class'"),
        "nested": data("classification_nested").query("rule == 'accuracy'").drop(columns="rule"),
    }
    from report_sections import sections as matched_sections
    sections.update(matched_sections(ROOT, TABLES))
    from report_layout import display_tables
    render = display_tables(sections, TABLES, markdown)
    for name in ("report.md", "analysis.md"):
        path = ROOT / name
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        for key, frame in sections.items():
            start, end = f"<!-- {key}:start -->", f"<!-- {key}:end -->"
            if start in text:
                prefix, rest = text.split(start, 1)
                _, suffix = rest.split(end, 1)
                text = f"{prefix}{start}\n\n{render(key, frame)}\n\n{end}{suffix}"
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
