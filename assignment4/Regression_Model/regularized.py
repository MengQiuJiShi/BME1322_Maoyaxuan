"""Run Ridge or Lasso with the same prepared folds and report coefficient paths."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge

from evaluation import evaluate, load_folds, reference, write_summary

RIDGE_ALPHAS = (0, 0.001, 0.01, 0.03, 0.1, 0.3, 1, 2, 3, 5, 7, 10, 15, 20,
                30, 50, 70, 100, 200, 500, 1000, 3000)
LASSO_ALPHAS = (0, 0.0001, 0.0003, 0.001, 0.002, 0.003, 0.005, 0.007, 0.01, 0.015,
                0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1, 2)


def run(kind, output):
    output.mkdir(exist_ok=True)
    folds = load_folds("Normalized")
    names = list(folds[0][1].columns)
    alphas, fixed = (RIDGE_ALPHAS, 1) if kind == "Ridge" else (LASSO_ALPHAS, 0.01)
    rows, fold_rows, coefficients = [], [], []
    runs = {}
    for alpha in alphas:
        def model(X, y):
            if alpha == 0:
                return LinearRegression()
            if kind == "Ridge":
                return Ridge(alpha=alpha)
            return Lasso(alpha=alpha, max_iter=10000, tol=1e-6)

        summary, detail, predictions, fits = evaluate(folds, model)
        values = np.array([fit.coef_ for fit in fits])
        n_zero = np.count_nonzero(values == 0, axis=1)
        rows.append(dict(alpha=alpha, **summary, avg_zero_coefficients=np.mean(n_zero)))
        fold_rows.append(detail.assign(alpha=alpha, zero_coefficients=n_zero))
        coefficients.append(pd.DataFrame(values, columns=names).assign(alpha=alpha, fold=detail["fold"]))
        runs[alpha] = (summary, predictions, values)
    best = max(runs, key=lambda a: runs[a][0]["r2"])
    table = pd.DataFrame(rows)
    table.to_csv(output / "sweep.csv", index=False)
    pd.concat(fold_rows, ignore_index=True).to_csv(output / "fold_metrics.csv", index=False)
    pd.concat(coefficients, ignore_index=True).to_csv(output / "coefficients_by_fold.csv", index=False)
    runs[best][1].to_csv(output / "best_predictions.csv", index=False)
    pd.DataFrame({
        "feature": names, "alpha_0": runs[0][2].mean(axis=0),
        "alpha_best": runs[best][2].mean(axis=0),
        "alpha_strong": runs[alphas[-1]][2].mean(axis=0),
        "best_zero_folds": (runs[best][2] == 0).sum(axis=0),
    }).to_csv(output / "coefficient_comparison.csv", index=False)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    positive = table[table["alpha"] > 0]
    axes[0].semilogx(positive["alpha"], positive["r2"], marker=".")
    axes[0].axhline(runs[0][0]["r2"], linestyle="--", color="gray")
    axes[0].set(xlabel="alpha", ylabel="Mean validation R²")
    for i, name in enumerate(names):
        axes[1].semilogx(alphas[1:], [runs[a][2].mean(axis=0)[i] for a in alphas[1:]], label=name)
    axes[1].set(xlabel="alpha", ylabel="Mean coefficient across folds")
    axes[1].legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=7)
    figure.savefig(output / "regularization.png", dpi=150)
    plt.close(figure)
    strong = runs[alphas[-1]]
    write_summary(output, kind, "使用 Dataset/Normalized/Test_B，只对五个连续特征做过标准化。",
                  [("无惩罚最小二乘", runs[0][0]), (f"参考参数 alpha={fixed}", runs[fixed][0]),
                   (f"扫描最佳 alpha={best}", runs[best][0]),
                   (f"最大惩罚 alpha={alphas[-1]}", strong[0]), ("训练均值参考线", reference(folds))],
                  [f"共扫 {len(alphas)} 组，包含无惩罚对照。",
                   f"最佳参数各折零系数数目为 {np.count_nonzero(runs[best][2] == 0, axis=1).tolist()}。",
                   f"最大惩罚各折零系数数目为 {np.count_nonzero(strong[2] == 0, axis=1).tolist()}。",
                   "不同类型的特征使用不同尺度，系数绝对值的跨特征比较需结合各列尺度。"])
