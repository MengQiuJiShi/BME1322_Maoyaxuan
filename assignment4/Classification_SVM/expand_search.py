"""Expand candidate preprocessing, SVM hyperparameters and decision thresholds."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    MinMaxScaler, OneHotEncoder, PowerTransformer, QuantileTransformer, RobustScaler, StandardScaler,
)
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from optimize_preprocessing import (
    BINARY, CATEGORICAL, CONTINUOUS, HERE, load, prepare,
)

OUTPUT = HERE / "Expanded_Results"
PREVIOUS = HERE / "Optimization_Results" / "sweep.csv"
THRESHOLDS = np.round(np.linspace(-0.4, 0.4, 81), 2)
DEFAULT_INDEX = int(np.flatnonzero(THRESHOLDS == 0)[0])
MODES = (
    "onehot_robust", "onehot_standard", "standard_all", "standard_continuous",
    "onehot_minmax", "onehot_power", "onehot_quantile", "onehot_robust_ca",
    "onehot_standard_ca", "onehot_robust_ordinal_slope",
)


def prepare_mode(X, y, splits, mode):
    if mode in MODES[:4]:
        return prepare(X, y, splits, mode)
    scalers = {
        "onehot_minmax": MinMaxScaler,
        "onehot_power": PowerTransformer,
        "onehot_quantile": lambda: QuantileTransformer(n_quantiles=50, output_distribution="normal",
                                                       random_state=42),
        "onehot_robust_ca": RobustScaler,
        "onehot_standard_ca": StandardScaler,
        "onehot_robust_ordinal_slope": RobustScaler,
    }
    categorical = CATEGORICAL.copy()
    passthrough = [*BINARY, "ca"]
    if mode.endswith("_ca"):
        categorical.append("ca")
        passthrough.remove("ca")
    if mode.endswith("_slope"):
        categorical.remove("slope")
        passthrough.append("slope")
    folds = []
    for train, test in splits:
        processor = ColumnTransformer([
            ("continuous", make_pipeline(SimpleImputer(strategy="median"), scalers[mode]()), CONTINUOUS),
            ("discrete", SimpleImputer(strategy="most_frequent"), passthrough),
            ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                          OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
             categorical),
        ])
        X_train = processor.fit_transform(X.iloc[train])
        X_test = processor.transform(X.iloc[test])
        folds.append((X_train, y[train], X_test, y[test], test))
    return folds


def evaluate(folds, kernel, c, g, weight, predictions=False):
    correct, tp, fp, negatives, positives, auc, saved = [], [], [], [], [], [], []
    for fold, (X_train, y_train, X_test, y_test, ids) in enumerate(folds, 1):
        model = SVC(kernel=kernel, C=c, gamma=g, class_weight={0: 1.0, 1: weight})
        score = model.fit(X_train, y_train).decision_function(X_test)
        truth = y_test == 1
        # ROC AUC as the fraction of correctly ordered positive/negative pairs, with half credit for ties.
        pos_score = score[truth]
        neg_score = score[~truth]
        comparison = pos_score[:, None] - neg_score
        auc.append((np.count_nonzero(comparison > 0) +
                    0.5 * np.count_nonzero(comparison == 0)) / comparison.size)
        decisions = score[:, None] > THRESHOLDS
        if np.any(score == 0):
            decisions[:, DEFAULT_INDEX] = model.predict(X_test).astype(bool)
        correct.append(np.mean(decisions == truth[:, None], axis=0))
        tp.append(decisions[truth].sum(axis=0))
        fp.append(decisions[~truth].sum(axis=0))
        negatives.append(len(neg_score))
        positives.append(len(pos_score))
        if predictions:
            saved.append((fold, ids, y_test, score, decisions))
    accuracy = np.mean(correct, axis=0)
    # Prefer the threshold nearest zero when scores tie.
    best_id = int(np.lexsort((np.abs(THRESHOLDS), -accuracy))[0])
    results = {}
    for tag, index in (("default", DEFAULT_INDEX), ("tuned", best_id)):
        true_pos = np.asarray(tp)[:, index]
        false_pos = np.asarray(fp)[:, index]
        total_pos = np.asarray(positives)
        total_neg = np.asarray(negatives)
        precision = np.divide(true_pos, true_pos + false_pos,
                              out=np.zeros(len(folds)), where=true_pos + false_pos != 0)
        results[tag] = dict(
            accuracy=float(accuracy[index]), auc=float(np.mean(auc)),
            recall=float(np.mean(true_pos / total_pos)),
            precision=float(np.mean(precision)), specificity=float(np.mean(1 - false_pos / total_neg)),
            f1=float(np.mean(2 * true_pos / (true_pos + false_pos + total_pos))),
            threshold=float(THRESHOLDS[index]),
        )
    return results, saved


def baseline_grid(mode, kernel, previous, rng):
    c_values = np.geomspace(0.006, 12, 28)
    if kernel == "linear":
        candidates = [(c, "scale", weight) for c in c_values
                      for weight in (0.7, 0.85, 1.0, 1.15, 1.4)]
    else:
        candidates = [(c, g, 1.0) for c in np.geomspace(0.035, 100, 15)
                      for g in np.geomspace(0.0015, 0.3, 15)]
        candidates.extend((float(c), float(g), float(w)) for c, g, w in zip(
            np.exp(rng.uniform(np.log(0.055), np.log(80), 190)),
            np.exp(rng.uniform(np.log(0.001), np.log(0.35), 190)),
            np.exp(rng.uniform(np.log(0.62), np.log(1.65), 190)),
        ))
    # Retest the strongest previous points on each representation, including new ones.
    source = previous[(previous["preprocessing"] == mode) & (previous["kernel"] == kernel)]
    if source.empty:
        source = previous[(previous["preprocessing"] == "onehot_robust") &
                          (previous["kernel"] == kernel)]
    candidates.extend((row.C, row.gamma if row.gamma == "scale" else float(row.gamma), 1.0)
                      for row in source.head(24).itertuples())
    return candidates


def refined_grid(first, kernel):
    candidates = []
    for metric in ("default_accuracy", "tuned_accuracy"):
        centers = []
        for row in sorted(first, key=lambda row: (row[metric], row["default_auc"]), reverse=True):
            c, g, w = row["C"], row["gamma"], row["positive_weight"]
            if any((g == old_g == "scale" or
                    (g != "scale" and old_g != "scale" and abs(np.log(g / old_g)) < 0.23))
                   and abs(np.log(c / old_c)) < 0.23 and abs(np.log(w / old_w)) < 0.16
                   for old_c, old_g, old_w in centers):
                continue
            centers.append((c, g, w))
            if len(centers) == 3:
                break
        for c, g, w in centers:
            c_grid = c * np.geomspace(0.77, 1.3, 9)
            g_grid = [g] if kernel == "linear" or g == "scale" else g * np.geomspace(0.77, 1.3, 7)
            w_grid = [w * 0.93, w, w * 1.07]
            candidates.extend((cc, gg, ww) for cc in c_grid for gg in g_grid for ww in w_grid)
    return candidates


def search(mode, kernel, folds, previous, rng):
    rows, seen = [], set()
    for stage in ("wide", "fine"):
        configs = baseline_grid(mode, kernel, previous, rng) if stage == "wide" else refined_grid(rows, kernel)
        for c, gamma, weight in configs:
            c, weight = round(float(c), 10), round(float(weight), 10)
            gamma = gamma if gamma == "scale" else round(float(gamma), 10)
            params = c, gamma, weight
            if params in seen:
                continue
            seen.add(params)
            result, _ = evaluate(folds, kernel, *params)
            row = dict(preprocessing=mode, kernel=kernel, stage=stage, C=c, gamma=gamma,
                       positive_weight=weight)
            row.update({f"{mode}_{metric}": value for mode, metrics in result.items()
                        for metric, value in metrics.items()})
            rows.append(row)
    return rows


def save_winner(best, folds, tag):
    metrics, saved = evaluate(folds, best["kernel"], best["C"], best["gamma"],
                              best["positive_weight"], predictions=True)
    assert abs(metrics[tag]["accuracy"] - best[f"{tag}_accuracy"]) < 1e-12
    index = int(np.flatnonzero(THRESHOLDS == metrics[tag]["threshold"])[0])
    pred = pd.concat([pd.DataFrame(dict(row_id=ids, fold=fold, num=y, decision_score=score,
                                        predicted=decisions[:, index].astype(int)))
                      for fold, ids, y, score, decisions in saved]).sort_values("row_id")
    assert np.array_equal(pred["row_id"], np.arange(len(pred)))
    pred.to_csv(OUTPUT / f"best_{tag}_predictions.csv", index=False)
    pd.crosstab(pred["num"], pred["predicted"]).to_csv(OUTPUT / f"best_{tag}_confusion.csv")


@threadpool_limits.wrap(limits=1)
def main():
    OUTPUT.mkdir(exist_ok=True)
    X, y, splits = load()
    previous = pd.read_csv(PREVIOUS)
    rng = np.random.default_rng(42)
    rows, fold_cache = [], {}
    for mode in MODES:
        folds = prepare_mode(X, y, splits, mode)
        fold_cache[mode] = folds
        for kernel in ("linear", "rbf"):
            candidates = search(mode, kernel, folds, previous, rng)
            rows.extend(candidates)
            print(mode, kernel, len(candidates),
                  f"default={max(r['default_accuracy'] for r in candidates):.6f}",
                  f"tuned={max(r['tuned_accuracy'] for r in candidates):.6f}", flush=True)
        pd.DataFrame(rows).to_csv(OUTPUT / "sweep.csv", index=False)

    sweep = pd.DataFrame(rows)
    lines = [
        "# 扩展 SVM 搜索", "",
        f"共 {len(sweep)} 组配置，覆盖 {len(MODES)} 种预处理、两个核、不同类别权重与 81 个阈值。",
        "每折仅用训练数据拟合预处理。准确率按五折平均，同分时按 AUC、召回率排序。",
        "同一五折用于搜索与评分，阈值成绩也属探索性结果。", "",
        "| 规则 | 预处理 | 核 | C | gamma | 正类权重 | 阈值 | Accuracy | AUC | Recall |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for tag in ("default", "tuned"):
        ranking = [f"{tag}_accuracy", f"{tag}_auc", f"{tag}_recall"]
        ranked = sweep.sort_values(ranking, ascending=False, kind="stable")
        ranked.groupby(["preprocessing", "kernel"], sort=False).head(1).to_csv(
            OUTPUT / f"best_by_group_{tag}.csv", index=False)
        best = ranked.iloc[0]
        save_winner(best, fold_cache[best["preprocessing"]], tag)
        lines.append(f"| {tag} | {best['preprocessing']} | {best['kernel']} | {best['C']:.7g} | "
                     f"{best['gamma']} | {best['positive_weight']:.7g} | {best[f'{tag}_threshold']:.2f} | "
                     f"{best[f'{tag}_accuracy']:.6f} | {best[f'{tag}_auc']:.6f} | "
                     f"{best[f'{tag}_recall']:.6f} |")
    report = "\n".join(lines) + "\n"
    (OUTPUT / "summary.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
