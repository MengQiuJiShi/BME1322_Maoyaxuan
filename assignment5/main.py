"""End-to-end pipeline entrypoint for Assignment 5.

Supports:
    python main.py --stage all      # Full reproduction (train -> infer -> explain -> ablations -> figures)
    python main.py --stage infer    # Re-run inference, calibration, selective prediction, and figures from checkpoints
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ablations import run_all_ablations
from data import resolve_data_path, CLASSES, load_arrays, resolve_baseline_scores_path
from explain import run_explain
from infer import (
    plot_reliability_comparison,
    plot_risk_coverage_comparison,
    run_inference,
)
from train import train_one_run


def plot_data_exploration(arrays: Dict[str, np.ndarray], fig_dir: Path) -> None:
    """Plot class distribution bar chart and 3 sample images per class."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    train_x, train_y = arrays["train_x"], arrays["train_y"]

    counts = [int((train_y == c).sum()) for c in range(len(CLASSES))]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    bars = ax.bar(CLASSES, counts, color="#4C78A8", edgecolor="black")
    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, cnt + 60, str(cnt), ha="center", fontsize=8)
    ax.set_ylabel("Training samples")
    ax.set_title("DermaMNIST Training Class Distribution (N=7007)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(len(CLASSES), 3, figsize=(4.5, 9.5))
    for c, name in enumerate(CLASSES):
        idxs = np.where(train_y == c)[0][:3]
        for j in range(3):
            ax = axes[c, j]
            ax.imshow(train_x[idxs[j]])
            if j == 0:
                ax.set_ylabel(f"{c}: {name}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("DermaMNIST Sample Images (3 per class, 28x28)", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "sample_grid.png", dpi=150)
    plt.close(fig)


def plot_training_curves(runs_dir: Path, fig_dir: Path, models: List[str], seeds: List[int]) -> None:
    """Plot train loss and validation macro-F1 curves from log.csv files."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))

    for m in models:
        losses_all, f1s_all = [], []
        epochs_x = None
        for s in seeds:
            log_file = runs_dir / f"{m}_s{s}" / "log.csv"
            if not log_file.is_file():
                continue
            eps, tr_l, va_f1 = [], [], []
            with open(log_file, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    eps.append(int(row["epoch"]))
                    tr_l.append(float(row["train_loss"]))
                    va_f1.append(float(row["val_macro_f1"]))
            if eps:
                epochs_x = eps
                losses_all.append(tr_l)
                f1s_all.append(va_f1)
        if epochs_x is None:
            continue
        loss_mean = np.mean(losses_all, axis=0)
        f1_mean = np.mean(f1s_all, axis=0)
        axes[0].plot(epochs_x, loss_mean, linewidth=2.0, label=m.upper())
        axes[1].plot(epochs_x, f1_mean, linewidth=2.0, label=m.upper())

    if not axes[0].lines:
        plt.close(fig)
        return
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Train Loss")
    axes[0].set_title("Training Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation macro-F1")
    axes[1].set_title("Validation macro-F1")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(fig_dir / "training_curves.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrices(infer_results: Dict[str, Dict[int, Dict[str, Any]]], fig_dir: Path) -> None:
    """Plot seed-0 confusion matrices for each available model."""
    available = [(m, d[min(d.keys())]) for m, d in infer_results.items() if d]
    if not available:
        return
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(available), figsize=(4.8 * len(available), 4.2), squeeze=False)
    for ax, (m, res) in zip(axes[0], available):
        cm = np.array(res["confusion"], dtype=int)
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(CLASSES)))
        ax.set_yticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(CLASSES, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{m.upper()} (seed {res.get('seed', 0)})")
        thresh = cm.max() / 2.0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(
                    j, i, str(cm[i, j]),
                    ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > thresh else "black",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(fig_dir / "confusion_matrices.png", dpi=150)
    plt.close(fig)


def build_summary_and_repro_check(
    infer_results: Dict[str, Dict[int, Dict[str, Any]]],
    out_path: Path,
    data_path: str,
) -> Dict[str, Any]:
    """Aggregate mean ± std metrics across seeds and check §2.5 reproduction tolerances."""
    metric_keys = ("acc", "bacc", "macro_f1", "auc_ovr", "auc_mel", "ece")
    # Assignment 5 errata, 2026-12-27. Only the macro-F1 tolerance changed.
    limits = {"macro_f1": 0.030, "acc": 0.015}
    summary: Dict[str, Any] = {
        "classes": list(CLASSES), "tolerances": limits, "models": {}, "repro_check": {}
    }

    baseline_path = resolve_baseline_scores_path(str(Path(data_path).with_name("baseline_scores.json")))
    baseline = json.load(open(baseline_path, encoding="utf-8")) if baseline_path else None

    for m, seed_map in infer_results.items():
        if not seed_map:
            continue
        m_entry: Dict[str, Any] = {"seeds": {}, "mean": {}, "std": {}}
        for s, res in sorted(seed_map.items()):
            m_entry["seeds"][str(s)] = {k: res[k] for k in metric_keys}
        for k in metric_keys:
            vals = [seed_map[s][k] for s in sorted(seed_map.keys())]
            m_entry["mean"][k] = float(np.mean(vals))
            m_entry["std"][k] = float(np.std(vals))
        # The course baseline's per_class_recall_mean actually contains F1.
        # Use our predictions for both metrics and verify each seed separately.
        for key, aggregate in (("per_class_recall", "bacc"), ("per_class_f1", "macro_f1")):
            values = np.array([seed_map[s][key] for s in sorted(seed_map)])
            expected = [seed_map[s][aggregate] for s in sorted(seed_map)]
            if values.shape != (len(seed_map), len(CLASSES)) or not np.allclose(
                values.mean(axis=1), expected, rtol=0, atol=1e-10
            ):
                raise ValueError(f"{m}: {key} is inconsistent with {aggregate}")
            m_entry[key + "_mean"] = values.mean(axis=0).tolist()
            m_entry[key + "_std"] = values.std(axis=0).tolist()
        summary["models"][m] = m_entry

        if baseline and m in baseline:
            checks = {}
            all_pass = True
            for s, res in sorted(seed_map.items()):
                s_str = str(s)
                if s_str in baseline[m]["seeds"]:
                    ref = baseline[m]["seeds"][s_str]
                    d_f1 = res["macro_f1"] - ref["macro_f1"]
                    d_acc = res["acc"] - ref["acc"]
                    passed = (abs(d_f1) <= limits["macro_f1"] + 1e-12
                              and abs(d_acc) <= limits["acc"] + 1e-12)
                    all_pass = all_pass and passed
                    checks[s_str] = {
                        "ours_macro_f1": res["macro_f1"],
                        "ref_macro_f1": ref["macro_f1"],
                        "delta_macro_f1": d_f1,
                        "ours_acc": res["acc"],
                        "ref_acc": ref["acc"],
                        "delta_acc": d_acc,
                        "passed": passed,
                    }
            missing = sorted({"0", "1", "2"} - set(checks))
            summary["repro_check"][m] = {
                "checked_passed": bool(checks) and all_pass,
                "complete": not missing,
                "missing_seeds": [int(seed) for seed in missing],
                "all_passed": all_pass if not missing else None,
                "seeds": checks,
            }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Assignment 5 master pipeline.")
    parser.add_argument("--stage", choices=["all", "infer"], required=True)
    parser.add_argument("--models", nargs="+", default=["mlp", "cnn", "vit"], choices=["mlp", "cnn", "vit"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--runs_dir", type=str, default="runs")
    parser.add_argument("--preds_dir", type=str, default="preds")
    parser.add_argument("--fig_dir", type=str, default="figures")
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--skip_ablations", action="store_true")
    parser.add_argument("--skip_explain", action="store_true")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    preds_dir = Path(args.preds_dir)
    fig_dir = Path(args.fig_dir)

    args.data = str(resolve_data_path(args.data))
    if args.epochs < 1 or args.num_workers < 0:
        parser.error("Expected positive epochs and nonnegative num_workers")
    if args.stage == "infer":
        for m in args.models:
            for s in args.seeds:
                ckpt = runs_dir / f"{m}_s{s}" / "best.pt"
                if not ckpt.is_file():
                    parser.error(f"Missing {ckpt}. Train with --stage all or specify --models and --seeds.")
    arrays = load_arrays(args.data)
    plot_data_exploration(arrays, fig_dir)

    if args.stage == "all":
        for m in args.models:
            for s in args.seeds:
                train_one_run(
                    model_name=m,
                    seed=s,
                    out_dir=runs_dir / f"{m}_s{s}",
                    data_path=args.data,
                    epochs=args.epochs,
                    num_workers=args.num_workers,
                )

    # Inference + calibration + selective prediction for all available checkpoints
    infer_results: Dict[str, Dict[int, Dict[str, Any]]] = {m: {} for m in args.models}
    for m in args.models:
        for s in args.seeds:
            ckpt = runs_dir / f"{m}_s{s}" / "best.pt"
            if not ckpt.is_file():
                raise FileNotFoundError(ckpt)
            out_csv = preds_dir / f"{m}_s{s}.csv"
            metrics_out = preds_dir / f"{m}_s{s}_metrics.json"
            infer_results[m][s] = run_inference(
                ckpt_path=ckpt,
                split="test",
                out_csv=out_csv,
                metrics_out=metrics_out,
                data_path=args.data,
                fit_temp=True,
            )

    plot_training_curves(runs_dir, fig_dir, args.models, args.seeds)
    plot_confusion_matrices(infer_results, fig_dir)

    # Reliability diagrams (before and after temperature scaling) & Risk-Coverage for seed 0
    s0 = args.seeds[0]
    ece_before, ece_after, rc_map = {}, {}, {}
    for m in args.models:
        if s0 in infer_results[m]:
            res = infer_results[m][s0]
            ece_before[m.upper()] = res["ece_details"]
            if "ece_after_temp_details" in res:
                ece_after[f"{m.upper()} (T={res['temperature']:.2f})"] = res["ece_after_temp_details"]
            rc_map[m.upper()] = res["risk_coverage"]

    if ece_before:
        plot_reliability_comparison(ece_before, fig_dir / "reliability_before_temp.png", "Reliability Diagram (Before Temp Scaling)")
    if ece_after:
        plot_reliability_comparison(ece_after, fig_dir / "reliability_after_temp.png", "Reliability Diagram (After Temp Scaling)")
    if rc_map:
        plot_risk_coverage_comparison(rc_map, fig_dir / "risk_coverage.png")

    build_summary_and_repro_check(infer_results, preds_dir / "summary_metrics.json", args.data)
    print("[main] Summary written to", preds_dir / "summary_metrics.json")

    if not args.skip_explain and {"cnn", "vit"} <= set(args.models):
        cnn_ckpt = runs_dir / f"cnn_s{s0}" / "best.pt"
        vit_ckpt = runs_dir / f"vit_s{s0}" / "best.pt"
        if cnn_ckpt.is_file() and vit_ckpt.is_file():
            run_explain(
                cnn_ckpt=cnn_ckpt,
                vit_ckpt=vit_ckpt,
                out_dir=fig_dir / "attribution",
                data_path=args.data,
            )

    if args.stage == "all" and not args.skip_ablations:
        ablations = run_all_ablations(
            runs_dir=runs_dir,
            fig_dir=fig_dir,
            data_path=args.data,
            epochs=args.epochs,
            num_workers=args.num_workers,
            seed=s0,
        )
        with (preds_dir / "ablations_summary.json").open("w", encoding="utf-8") as f:
            json.dump(ablations, f, indent=2)

    print("[main] Pipeline finished successfully.")


if __name__ == "__main__":
    main()
