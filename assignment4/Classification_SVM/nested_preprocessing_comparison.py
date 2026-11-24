"""Compare the same inner model grid across preprocessing choices."""

from itertools import product

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from expand_search import evaluate
from optimize_preprocessing import load, prepare
from weighted_preprocessing import OUT, predictions, summarize

OUTPUT = OUT / "Matched_Nested"
MODES = ("standard_all", "standard_continuous", "onehot_standard", "onehot_robust")
CONFIGS = [
    *(("linear", c, "scale", w) for c, w in product(
        (0.01, 0.023, 0.05, 0.09, 0.2, 0.5, 1, 3), (0.85, 1, 1.07))),
    *(("rbf", c, g, w) for c, g, w in product(
        (0.125, 0.18, 0.234375, 0.32, 0.6, 1.2, 3, 10),
        (0.003, 0.01, 0.018, 0.025, 0.03, 0.04, 0.065), (0.85, 1, 1.07))),
]


@threadpool_limits.wrap(limits=1)
def main():
    OUTPUT.mkdir(exist_ok=True)
    X, y, splits = load()
    selected, frames = [], []
    for number, (train, test) in enumerate(splits, 1):
        inner = [(np.setdiff1d(train, val), val) for i, (_, val) in enumerate(splits, 1) if i != number]
        assert all(not np.intersect1d(test, ids).size for split in inner for ids in split)
        for mode in MODES:
            candidates = []
            prepared = prepare(X, y, inner, mode)
            for kernel, c, gamma, weight in CONFIGS:
                result, _ = evaluate(prepared, kernel, c, gamma, weight)
                candidates.append(dict(kernel=kernel, C=c, gamma=gamma, positive_weight=weight,
                                       **{f"{tag}_{k}": v for tag, scores in result.items()
                                          for k, v in scores.items()}))
            outer = prepare(X, y, [(train, test)], mode)
            for rule, tag, key in (("accuracy", "default", "default_accuracy"),
                                   ("auc", "default", "default_auc"),
                                   ("threshold", "tuned", "tuned_accuracy")):
                best = max(candidates, key=lambda row: (row[key], row[f"{tag}_auc"], row[f"{tag}_recall"]))
                selected.append(dict(fold=number, mode=mode, rule=rule, **best))
                frames.extend(frame.assign(fold=number, mode=mode, rule=rule)
                              for frame in predictions(outer, best, tag))
        print(f"Outer fold {number} complete", flush=True)
    pd.DataFrame(selected).to_csv(OUTPUT / "selection.csv", index=False)
    detail = pd.concat(frames).sort_values(["mode", "rule", "row_id"])
    detail.to_csv(OUTPUT / "predictions.csv", index=False)
    rows = []
    for (mode, rule), group in detail.groupby(["mode", "rule"]):
        assert group["row_id"].tolist() == list(range(len(y)))
        acc, auc, recall = summarize(group)
        rows.append(dict(mode=mode, rule=rule, accuracy=acc, auc=auc, recall=recall))
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT / "comparison.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
