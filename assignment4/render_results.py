"""Generate figures and a stable set of report tables from the experiment outputs."""

import json
import os
from shutil import copy2
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from workflow import FIGURES, ROOT, TABLES, run

CLASSIFICATION = ROOT / "Classification_SVM"
REGRESSION = ROOT / "Regression_Model"
ABLATION = ROOT / "Ablation_Study" / "Results"
COURSE = ROOT / "Baseline" / "Result" / "Test_A"
BLUE, ORANGE = "#245b82", "#ba5b32"


def read(path):
    return pd.read_csv(path)


def save(fig, name):
    fig.savefig(FIGURES / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def dataset_plot():
    frame = read(ROOT / "assignment4-data" / "heart_cleveland.csv")
    groups = frame.groupby("num")
    grades = sorted(groups.groups)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    axes[0].bar(grades, groups.size(), color=BLUE)
    axes[0].set(xlabel="Severity grade", ylabel="Patients", xticks=grades)
    axes[1].boxplot([groups.get_group(g)["oldpeak"] for g in grades], tick_labels=grades)
    axes[1].set(xlabel="Severity grade", ylabel="Exercise ST depression (oldpeak)")
    save(fig, "dataset.png")


def linear_plot():
    sources = [
        ("Continuous scaling", CLASSIFICATION / "Linear_Kernel/Accuracy_Results/sweep.csv"),
        ("Course: all columns scaled", COURSE / "Linear_Broad_Sweep/sweep.csv"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for label, path in sources:
        curve = read(path).sort_values("C")
        for ax, key, title in zip(axes, ("accuracy", "auc"), ("Validation accuracy", "Validation AUC")):
            ax.semilogx(curve["C"], curve[key], marker=".", markersize=4, linewidth=1.3, label=label)
            ax.set(xlabel="C", ylabel=title)
    axes[0].legend(fontsize=8)
    save(fig, "linear_svm_c_scan.png")


def rbf_plot():
    sweep = read(CLASSIFICATION / "RBF_Kernel/Results/sweep.csv")
    cs = sorted(sweep["C"].unique())
    gs = ["scale", *sorted((g for g in sweep["gamma"].unique() if g != "scale"), key=float)]
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.2), layout="constrained")
    for ax, metric, title in zip(axes, ("auc", "accuracy"), ("Mean validation AUC", "Mean validation accuracy")):
        grid = sweep.pivot(index="C", columns="gamma", values=metric).loc[cs, gs]
        im = ax.imshow(grid, aspect="auto", cmap="viridis")
        y, x = np.unravel_index(np.argmax(grid.to_numpy()), grid.shape)
        ax.scatter(x, y, facecolors="none", edgecolors="white", s=100, linewidth=1.5)
        ax.set(xticks=range(len(gs)), xticklabels=gs, yticks=range(len(cs)),
               yticklabels=[f"{c:g}" for c in cs], xlabel="gamma", ylabel="C", title=title)
        ax.tick_params(axis="x", rotation=45)
        fig.colorbar(im, ax=ax, shrink=0.8)
    save(fig, "rbf_c_gamma_heatmaps.png")

    numeric = sweep[(sweep["C"] == 10) & (sweep["gamma"] != "scale")].copy()
    numeric["gamma"] = numeric["gamma"].astype(float)
    numeric = numeric.sort_values("gamma")
    fig, ax = plt.subplots(figsize=(6.2, 3.6), layout="constrained")
    ax.semilogx(numeric["gamma"], numeric["train_auc"], "o-", label="Train AUC", color=ORANGE)
    ax.semilogx(numeric["gamma"], numeric["auc"], "o-", label="Validation AUC", color=BLUE)
    ax.set(xlabel="gamma", ylabel="Mean AUC", title="RBF sensitivity at C=10")
    ax.legend()
    save(fig, "rbf_train_validation_gap.png")

    comparisons = [
        ("Continuous scaling", CLASSIFICATION / "RBF_Kernel/Accuracy_Results/sweep.csv"),
        ("Course: all columns scaled", COURSE / "RBF_Broad_Sweep/sweep.csv"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained")
    for ax, (title, path) in zip(axes, comparisons):
        values = read(path)
        values = values[values["gamma"] != "scale"].copy()
        values["gamma"] = values["gamma"].astype(float)
        dot = ax.scatter(values["gamma"], values["C"], c=values["accuracy"], cmap="viridis",
                         vmin=0.65, vmax=0.86, s=16)
        best = values.loc[values["accuracy"].idxmax()]
        ax.scatter(best["gamma"], best["C"], s=105, facecolors="none",
                   edgecolors=ORANGE, linewidths=1.5)
        ax.set(xscale="log", yscale="log", xlabel="gamma", ylabel="C", title=title)
    fig.colorbar(dot, ax=axes, label="Mean validation accuracy")
    save(fig, "rbf_broad_accuracy.png")


def preprocessing_plot():
    nested = read(CLASSIFICATION / "Weighted_Preprocessing/Matched_Nested/comparison.csv")
    nested = nested.loc[nested["rule"] == "accuracy"].sort_values("accuracy")
    labels = {"standard_all": "All columns standardized", "standard_continuous": "Continuous z-score",
              "onehot_standard": "One-hot + z-score", "onehot_robust": "One-hot + robust scaling"}
    labels = nested["mode"].map(labels)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, layout="constrained")
    for ax, metric, title in zip(axes, ("accuracy", "auc"), ("Outer-fold accuracy", "Outer-fold AUC")):
        ax.barh(labels, nested[metric], color=[BLUE]*3+[ORANGE])
        ax.set(xlabel=title, xlim=(0, 1))
        for i, value in enumerate(nested[metric]):
            ax.text(value + 0.01, i, f"{value:.3f}", va="center", fontsize=8)
    save(fig, "classification_preprocessing_nested.png")


def expansion_plot():
    path = CLASSIFICATION / "Expanded_Results/sweep.csv"
    grid = read(path)
    counts = grid.groupby("preprocessing").size()
    leaders = grid.groupby("preprocessing")[["default_accuracy", "tuned_accuracy"]].max()
    leaders = leaders.sort_values("default_accuracy")
    fig, ax = plt.subplots(figsize=(9.3, 5.2), layout="constrained")
    positions = np.arange(len(leaders))
    ax.scatter(leaders["default_accuracy"], positions - 0.12, color=BLUE, label="Default threshold")
    ax.scatter(leaders["tuned_accuracy"], positions + 0.12, color=ORANGE, label="Tuned threshold")
    ax.set(yticks=positions, yticklabels=[f"{name.replace('_', ' ')} ({counts[name]:,})" for name in leaders.index],
           xlabel="Highest mean accuracy on the search folds", ylabel="Preprocessing (configurations)")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right")
    save(fig, "expanded_search_accuracy.png")


def ablation_plot():
    features = read(ABLATION / "01_feature_removal.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, metric, title in zip(axes, ("accuracy", "r2"), ("Classification accuracy", "Regression R²")):
        columns = features.pivot(index="model", columns="features", values=metric).dropna()
        x = np.arange(len(columns))
        ax.bar(x - 0.18, columns["all"], 0.36, label="All features", color=BLUE)
        ax.bar(x + 0.18, columns["drop_ca_thal"], 0.36, label="Without ca and thal", color=ORANGE)
        ax.set(xticks=x, xticklabels=columns.index, ylabel=title)
        ax.legend(fontsize=8)
    save(fig, "ablation_features.png")

    scaling = read(ABLATION / "02_svm_scaling.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    for ax, (kernel, data) in zip(axes, scaling.groupby("kernel")):
        for scale, group in data.groupby("scale"):
            ax.semilogx(group["C"], group["auc"], "o-", markersize=3, label=scale)
        ax.set(xlabel="C", ylabel="Validation AUC", title=kernel.upper())
        ax.legend(fontsize=8)
    save(fig, "ablation_svm_scaling.png")

    seeds = read(ABLATION / "03_random_splits.csv")
    fixed = read(ABLATION / "03_split_summary.csv").iloc[0]["fixed_r2"]
    fig, ax = plt.subplots(figsize=(6.5, 3.5), layout="constrained")
    ax.scatter(seeds["seed"], seeds["r2"], color=BLUE)
    ax.axhline(fixed, color=ORANGE, linestyle="--", label="Fixed five-fold mean")
    ax.set(xlabel="80/20 split seed", ylabel="Test R²", xticks=seeds["seed"])
    ax.legend(fontsize=8)
    save(fig, "ablation_random_splits.png")

    capacity = read(ABLATION / "04_ridge_capacity.csv")
    fig, ax = plt.subplots(figsize=(6.5, 3.5), layout="constrained")
    for mode, group in capacity.groupby("mode"):
        ax.semilogx(group["alpha"], group["r2"], "o-", markersize=4, label=mode)
    ax.set(xlabel="Ridge alpha", ylabel="Validation R²")
    ax.legend()
    save(fig, "ablation_ridge_capacity.png")


def tables():
    selected = {
        "selected_parameters.csv": ABLATION / "selected_parameters.csv",
        "feature_ablation.csv": ABLATION / "01_feature_removal.csv",
        "svm_scaling.csv": ABLATION / "02_svm_scaling.csv",
        "split_summary.csv": ABLATION / "03_split_summary.csv",
        "ridge_capacity.csv": ABLATION / "04_ridge_capacity.csv",
        "classification_nested.csv": CLASSIFICATION / "Weighted_Preprocessing/Matched_Nested/comparison.csv",
        "regression_comparison.csv": REGRESSION / "Preprocessing_Results/comparison.csv",
        "structured_regression.csv": REGRESSION / "Structured_Target_Results/nested_summary.csv",
    }
    for name, path in selected.items():
        copy2(path, TABLES / name)
    run("discussion_metrics.py")
    audit_tables()


def audit_tables():
    extra = os.environ.get("PRACTICE_XLSX_LIBS")
    if extra:
        sys.path.append(extra)
    official = []
    for task in ("Test_A", "Test_B"):
        workbook = ROOT / "Baseline" / "Result" / task / "Hyperparameter_Sweep.xlsx"
        frame = pd.read_excel(workbook, sheet_name="Baseline_Check").assign(task=task)
        official.append(frame)
    audit = pd.concat(official, ignore_index=True)
    audit.to_csv(TABLES / "baseline_reproducibility.csv", index=False)
    if len(audit) != 45 or audit["最大绝对差"].max() > 0.01:
        raise ValueError("Incomplete course baseline audit.")
    reference = audit.pivot(index="模型", columns="指标", values="课程基线")

    def baseline(name, fields):
        return {f"course_{key}": reference.loc[name, key] for key in fields}

    cls_fields = ("accuracy", "precision", "recall", "f1", "auc")
    candidates = read(TABLES / "regression_as_classifier.csv")
    cls = []
    for row in candidates.loc[candidates["model"].str.startswith("SVM ")].to_dict("records"):
        kernel = row["model"].split()[1]
        cls.append({**row, **baseline(f"SVM ({'RBF' if kernel == 'rbf' else kernel})", cls_fields)})
    cls.extend(candidates.loc[candidates["model"] == "Training majority class"].to_dict("records"))
    pd.DataFrame(cls).to_csv(TABLES / "classification_main.csv", index=False)

    reg_fields = ("r2", "mae", "rmse")
    models = {"tree": "Regression Tree (d=3)", "ridge": "Ridge (alpha=1)",
              "lasso": "Lasso (alpha=0.01)"}
    reg = []
    for row in read(ABLATION / "01_feature_removal.csv").query("features == 'all'").to_dict("records"):
        if row["model"] in models:
            reg.append({"model": row["model"], **{key: row[key] for key in reg_fields},
                        **baseline(models[row["model"]], reg_fields)})
        elif row["model"] == "ordinal":
            reg.append({"model": row["model"], **{key: row[key] for key in reg_fields}})
    raw = read(ROOT / "assignment4-data/heart_cleveland.csv")
    split_spec = json.loads(
        (ROOT / "assignment4-data/splits.json").read_text(encoding="utf-8"))["cleveland"]
    errors = []
    y = raw["num"].to_numpy()
    for fold in split_spec["folds"]:
        train = np.setdiff1d(np.arange(len(y)), fold)
        error = y[fold] - y[train].mean()
        mse = np.mean(error**2)
        errors.append((1 - mse / np.var(y[fold]), np.mean(np.abs(error)), mse))
    r2, mae, mse = np.mean(errors, axis=0)
    reg.append(dict(model="Training mean", r2=r2, mae=mae, rmse=np.sqrt(mse)))
    pd.DataFrame(reg).to_csv(TABLES / "regression_main.csv", index=False)
    fields = raw.agg(["min", "max"]).T.assign(missing=raw.isna().sum())
    fields.to_csv(TABLES / "data_ranges.csv", index_label="column")


def threshold_plot():
    scores = read(TABLES / "regression_as_classifier.csv")
    fig, ax = plt.subplots(figsize=(6.4, 3.7), layout="constrained")
    ridge = scores[scores["model"] == "Direct Ridge as classifier"]
    ax.plot(ridge["threshold"], ridge["accuracy"], "o-", color=BLUE, label="Ridge accuracy")
    ax.plot(ridge["threshold"], ridge["f1"], "s-", color=ORANGE, label="Ridge F1")
    svm = scores[scores["model"] == "SVM rbf"].iloc[0]
    ax.axhline(svm["accuracy"], color=BLUE, linestyle="--", label="RBF accuracy")
    ax.axhline(svm["f1"], color=ORANGE, linestyle="--", label="RBF F1")
    ax.set(xlabel="Threshold on predicted severity", ylabel="Fixed-fold mean score",
           xticks=ridge["threshold"])
    ax.legend(fontsize=8)
    save(fig, "regression_as_classifier.png")


def regression_preprocessing_plot():
    best = read(REGRESSION / "Preprocessing_Results/best_by_method.csv")
    best = best.loc[best["model"].isin(["ridge", "lasso"])]
    scores = best.pivot(index="mode", columns="model", values="r2").sort_values("ridge")
    labels = [label.replace("_", " ") for label in scores.index]
    y = np.arange(len(scores))
    fig, ax = plt.subplots(figsize=(8.2, 4.4), layout="constrained")
    ax.barh(y - 0.17, scores["ridge"], 0.34, color=BLUE, label="Ridge")
    ax.barh(y + 0.17, scores["lasso"], 0.34, color=ORANGE, label="Lasso")
    ax.set(yticks=y, yticklabels=labels, xlabel="Highest mean R² on the search folds")
    ax.legend()
    save(fig, "regression_preprocessing_scan.png")


def main(recompute_scans=False):
    FIGURES.mkdir(exist_ok=True)
    TABLES.mkdir(exist_ok=True)
    dataset_plot()
    linear_plot()
    rbf_plot()
    preprocessing_plot()
    expansion_plot()
    regression_preprocessing_plot()
    ablation_plot()
    for name, source in (
        ("tree_pruning_scans.png", "Regression_Tree/Results/pruning_sweeps.png"),
        ("pruned_tree.png", "Regression_Tree/Results/pruned_tree.png"),
        ("ridge_alpha_scan.png", "Ridge_Regression/Results/regularization.png"),
        ("lasso_alpha_scan.png", "Lasso_Regression/Results/regularization.png"),
    ):
        copy2(REGRESSION / source, FIGURES / name)
    tables()
    from scan_figures import draw, extra
    if recompute_scans:
        extra(ROOT, ROOT)
    draw(ROOT)
    threshold_plot()
    run("report_tables.py")
    print(f"Generated {len(list(FIGURES.glob('*.png')))} figures and "
          f"{len(list(TABLES.glob('*.csv')))} final tables.", flush=True)


if __name__ == "__main__":
    main()
