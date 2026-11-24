"""Compare depth-limited trees and fold-local cost-complexity pruning."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeRegressor, plot_tree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from evaluation import PRACTICE, evaluate, load_folds, reference, write_summary

SEED = 42
POSITIONS = (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75,
             0.8, 0.825, 0.85, 0.875, 0.9, 0.925, 0.95, 0.975, 0.99, 1)


def path_alpha(X, y, position):
    alphas = DecisionTreeRegressor(random_state=SEED).cost_complexity_pruning_path(X, y).ccp_alphas
    return float(alphas[round(position * (len(alphas) - 1))])


def depth_run(folds, depth):
    return evaluate(folds, lambda X, y: DecisionTreeRegressor(max_depth=depth, random_state=SEED))


def pruning_run(folds, pos):
    return evaluate(folds, lambda X, y: DecisionTreeRegressor(
        ccp_alpha=path_alpha(X, y, pos), random_state=SEED))


def result_rows(method, configuration, result):
    metrics, detail, _, models = result
    detail = detail.assign(method=method, parameter=configuration,
                           depth=[model.get_depth() for model in models],
                           leaves=[model.get_n_leaves() for model in models],
                           ccp_alpha=[model.ccp_alpha for model in models])
    leaf_samples = np.concatenate([
        model.tree_.n_node_samples[model.tree_.children_left == -1] for model in models
    ])
    summary = dict(method=method, parameter=configuration, **metrics,
                   depth=detail["depth"].mean(), leaves=detail["leaves"].mean(),
                   median_leaf_samples=np.median(leaf_samples),
                   singleton_leaf_fraction=np.mean(leaf_samples == 1))
    return summary, detail


def draw_pruned_tree(output, pos):
    raw = pd.read_csv(PRACTICE / "assignment4-data" / "heart_cleveland.csv")
    X, y = raw.drop(columns="num"), raw["num"]
    imputed = SimpleImputer(strategy="median").fit_transform(X)
    alpha = path_alpha(imputed, y, pos)
    model = make_pipeline(SimpleImputer(strategy="median"),
                          DecisionTreeRegressor(ccp_alpha=alpha, random_state=SEED)).fit(X, y)[-1]
    figure, ax = plt.subplots(figsize=(max(14, model.get_n_leaves() * 0.9), 8), layout="constrained")
    plot_tree(model, feature_names=list(X.columns), filled=True, rounded=True, fontsize=8, ax=ax)
    ax.set_title(f"Full-data illustration of post-pruned tree (ccp_alpha={alpha:.5g})")
    figure.savefig(output / "pruned_tree.png", dpi=160)
    plt.close(figure)
    children = (0, model.tree_.children_left[0], model.tree_.children_right[0])
    return [f"`{X.columns[model.tree_.feature[i]]} ≤ {model.tree_.threshold[i]:.4g}`"
            for i in children if i >= 0 and model.tree_.feature[i] >= 0]


def main():
    output = HERE / "Results"
    output.mkdir(exist_ok=True)
    folds = load_folds("Imputed")
    full = depth_run(folds, None)
    maximum = max(model.get_depth() for model in full[3])
    depths = {depth: depth_run(folds, depth) for depth in range(1, maximum + 1)}
    depths[None] = full
    pruning = {pos: pruning_run(folds, pos) for pos in POSITIONS}
    best_depth = max(depths, key=lambda d: depths[d][0]["r2"])
    best_mae_depth = min(depths, key=lambda d: depths[d][0]["mae"])
    best_pos = max(pruning, key=lambda pos: pruning[pos][0]["r2"])
    depth_result, pruning_result = depths[best_depth], pruning[best_pos]
    depth_result[2].to_csv(output / "pre_pruning_predictions.csv", index=False)
    pruning_result[2].to_csv(output / "post_pruning_predictions.csv", index=False)
    rows, details = [], []
    for method, runs in (("max_depth", depths), ("pruning_path_position", pruning)):
        for config, result in runs.items():
            summary, detail = result_rows(method, str(config), result)
            rows.append(summary)
            details.append(detail)
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "sweep.csv", index=False)
    pd.concat(details, ignore_index=True).to_csv(output / "fold_metrics.csv", index=False)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, (method, group) in zip(axes, summary.groupby("method", sort=False)):
        ax.plot(range(len(group)), group["r2"], marker=".")
        ticks = list(range(0, len(group), 2))
        ax.set(xticks=ticks, xticklabels=group["parameter"].iloc[ticks],
               xlabel=method, ylabel="Mean validation R²")
        ax.tick_params(axis="x", labelrotation=35)
    figure.savefig(output / "pruning_sweeps.png", dpi=150)
    plt.close(figure)
    splits = draw_pruned_tree(output, best_pos)
    write_summary(output, "回归树", "使用 Dataset/Imputed/Test_B，特征使用原量纲。",
                  [("固定深度 3", depths[3][0]), ("不限制深度", full[0]),
                   (f"最优预剪枝 max_depth={best_depth}", depth_result[0]),
                   (f"最优后剪枝路径位置={best_pos}", pruning_result[0]),
                   ("训练均值参考线", reference(folds))],
                  [f"共扫 {len(depths)} 个深度配置和 {len(pruning)} 个路径位置。",
                   f"路径位置是每折训练剪枝路径上的相对位置，各折实际 ccp_alpha 见 fold_metrics.csv。",
                   f"按 MAE 选择的预剪枝深度为 {best_mae_depth}，MAE 为 {depths[best_mae_depth][0]['mae']:.6f}。",
                   f"示意树用全数据重拟合，仅用于查看结构。根和下一层的分裂为 {'、'.join(splits)}。"])


if __name__ == "__main__":
    main()
