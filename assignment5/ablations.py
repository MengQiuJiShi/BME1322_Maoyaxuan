"""Mandatory ablations & controls (handout §4.2 widened MLP & §4.8.1–4.8.3).

1. Data volume curve (§4.8.1): 10%, 25%, 50%, 100% nested subsets for MLP/CNN/ViT (seed 0).
2. Position embedding ablation (§4.8.2): ViT with pos_embed zeroed & frozen + rollout comparison.
3. Input mask probe (§4.8.3): CNN trained on border_only (outer 4px) vs center_only (center 20x20).
4. Widened MLP control (§4.2): SmallMLP(hidden=512, ~1.47M params, seed 0).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from data import CLASSES, load_arrays
from explain import compute_attention_rollout
from infer import load_checkpoint
from train import train_one_run


def run_data_curve(
    runs_dir: Path,
    fig_dir: Path,
    data_path: Optional[str],
    epochs: int,
    num_workers: int,
    seed: int = 0,
) -> Dict[str, Any]:
    """Run §4.8.1 data volume curve across 10%, 25%, 50%, 100% nested subsets."""
    fracs = [0.10, 0.25, 0.50, 1.00]
    results: Dict[str, Dict[str, float]] = {"mlp": {}, "cnn": {}, "vit": {}}

    for model_name in ("mlp", "cnn", "vit"):
        for frac in fracs:
            pct = int(round(frac * 100))
            if frac == 1.0 and (runs_dir / f"{model_name}_s{seed}" / "train_summary.json").is_file():
                with open(runs_dir / f"{model_name}_s{seed}" / "train_summary.json", encoding="utf-8") as f:
                    summary = json.load(f)
            else:
                out = runs_dir / "ablations" / f"data_{model_name}_{pct}pct_s{seed}"
                summary = train_one_run(
                    model_name=model_name,
                    seed=seed,
                    out_dir=out,
                    data_path=data_path,
                    epochs=epochs,
                    num_workers=num_workers,
                    subset_frac=frac,
                )
            results[model_name][f"{pct}%"] = float(summary["macro_f1"])

    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    x_vals = [10, 25, 50, 100]
    for model_name, marker in (("mlp", "o"), ("cnn", "s"), ("vit", "^")):
        y_vals = [results[model_name][f"{p}%"] for p in x_vals]
        ax.plot(x_vals, y_vals, marker=marker, linewidth=2.0, label=model_name.upper())
    ax.set_xticks(x_vals)
    ax.set_xticklabels(["10%", "25%", "50%", "100%"])
    ax.set_xlabel("Training Data Fraction (nested subsets)")
    ax.set_ylabel("Test macro-F1")
    ax.set_title(f"Ablation 1: Data Volume Curve (seed {seed})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "ablation_data_curve.png", dpi=150)
    plt.close(fig)
    return results


def run_pos_embed_ablation(
    runs_dir: Path,
    fig_dir: Path,
    data_path: Optional[str],
    epochs: int,
    num_workers: int,
    seed: int = 0,
) -> Dict[str, Any]:
    """Run §4.8.2 ViT zero+frozen pos_embed ablation and plot rollout comparison."""
    out = runs_dir / "ablations" / f"vit_no_pos_s{seed}"
    no_pos_summary = train_one_run(
        model_name="vit",
        seed=seed,
        out_dir=out,
        data_path=data_path,
        epochs=epochs,
        num_workers=num_workers,
        freeze_pos_embed=True,
    )

    std_ckpt = runs_dir / f"vit_s{seed}" / "best.pt"
    no_pos_ckpt = out / "best.pt"
    result: Dict[str, Any] = {
        "no_pos_macro_f1": float(no_pos_summary["macro_f1"]),
        "no_pos_acc": float(no_pos_summary["acc"]),
    }

    if std_ckpt.is_file():
        with open(runs_dir / f"vit_s{seed}" / "train_summary.json", encoding="utf-8") as f:
            std_sum = json.load(f)
        result["with_pos_macro_f1"] = float(std_sum["macro_f1"])
        result["delta_macro_f1"] = result["no_pos_macro_f1"] - result["with_pos_macro_f1"]

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        vit_std, meta = load_checkpoint(std_ckpt, device)
        vit_nopos, _ = load_checkpoint(no_pos_ckpt, device)
        tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(meta["mean"], meta["std"]),
        ])
        arrays = load_arrays(data_path)
        test_x, test_y = arrays["test_x"], arrays["test_y"]
        sample_ids = [0, 1, 2]

        fig, axes = plt.subplots(len(sample_ids), 3, figsize=(8.0, 2.5 * len(sample_ids)), squeeze=False)
        for r, idx in enumerate(sample_ids):
            x = tf(Image.fromarray(test_x[idx])).unsqueeze(0).to(device)
            r_std = compute_attention_rollout(vit_std, x)["rollout_28x28"]
            r_nop = compute_attention_rollout(vit_nopos, x)["rollout_28x28"]

            axes[r, 0].imshow(test_x[idx])
            axes[r, 0].set_ylabel(f"idx={idx}\n({CLASSES[test_y[idx]]})")
            axes[r, 0].set_xticks([])
            axes[r, 0].set_yticks([])

            axes[r, 1].imshow(test_x[idx])
            axes[r, 1].imshow(r_std, cmap="jet", alpha=0.4, vmin=0, vmax=1)
            axes[r, 1].axis("off")

            axes[r, 2].imshow(test_x[idx])
            axes[r, 2].imshow(r_nop, cmap="jet", alpha=0.4, vmin=0, vmax=1)
            axes[r, 2].axis("off")

        axes[0, 0].set_title("Input")
        axes[0, 1].set_title("ViT Rollout (with pos_embed)")
        axes[0, 2].set_title("ViT Rollout (zero/frozen pos_embed)")
        fig.suptitle("Ablation 2: Effect of Removing Positional Embedding on Rollout")
        fig.tight_layout()
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fig_dir / "ablation_pos_embed_rollout.png", dpi=150)
        plt.close(fig)

    return result


def run_mask_probe(
    runs_dir: Path,
    fig_dir: Path,
    data_path: Optional[str],
    epochs: int,
    num_workers: int,
    seed: int = 0,
) -> Dict[str, Any]:
    """Run §4.8.3 input mask probe: CNN on border_only vs center_only."""
    border_sum = train_one_run(
        model_name="cnn",
        seed=seed,
        out_dir=runs_dir / "ablations" / f"cnn_border_only_s{seed}",
        data_path=data_path,
        epochs=epochs,
        num_workers=num_workers,
        mask_mode="border_only",
    )
    center_sum = train_one_run(
        model_name="cnn",
        seed=seed,
        out_dir=runs_dir / "ablations" / f"cnn_center_only_s{seed}",
        data_path=data_path,
        epochs=epochs,
        num_workers=num_workers,
        mask_mode="center_only",
    )
    full_acc, full_f1 = None, None
    full_path = runs_dir / f"cnn_s{seed}" / "train_summary.json"
    if full_path.is_file():
        with open(full_path, encoding="utf-8") as f:
            full_sum = json.load(f)
        full_acc = float(full_sum["acc"])
        full_f1 = float(full_sum["macro_f1"])

    res = {
        "border_only": {"acc": float(border_sum["acc"]), "macro_f1": float(border_sum["macro_f1"])},
        "center_only": {"acc": float(center_sum["acc"]), "macro_f1": float(center_sum["macro_f1"])},
        "full_input": {"acc": full_acc, "macro_f1": full_f1},
        "majority_baseline_acc": 0.669,
    }

    fig_dir.mkdir(parents=True, exist_ok=True)
    labels = ["Border only\n(outer 4px)", "Center only\n(center 20x20)"]
    accs = [res["border_only"]["acc"], res["center_only"]["acc"]]
    f1s = [res["border_only"]["macro_f1"], res["center_only"]["macro_f1"]]
    if full_acc is not None and full_f1 is not None:
        labels.append("Full input\n(28x28)")
        accs.append(full_acc)
        f1s.append(full_f1)

    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.bar(x - w / 2, accs, w, label="Accuracy")
    ax.bar(x + w / 2, f1s, w, label="macro-F1")
    ax.axhline(0.669, color="red", linestyle="--", linewidth=1.0, label="Majority baseline acc (0.669)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Ablation 3: Input Mask Probe (CNN, seed 0)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "ablation_mask_probe.png", dpi=150)
    plt.close(fig)
    return res


def run_widened_mlp(
    runs_dir: Path,
    data_path: Optional[str],
    epochs: int,
    num_workers: int,
    seed: int = 0,
) -> Dict[str, Any]:
    """Run §4.2 widened MLP (hidden=512, ~1.47M params) control."""
    out = runs_dir / "ablations" / f"mlp_wide512_s{seed}"
    wide_sum = train_one_run(
        model_name="mlp",
        seed=seed,
        out_dir=out,
        data_path=data_path,
        epochs=epochs,
        num_workers=num_workers,
        hidden=512,
    )
    return {
        "params": wide_sum["params"],
        "acc": float(wide_sum["acc"]),
        "bacc": float(wide_sum["bacc"]),
        "macro_f1": float(wide_sum["macro_f1"]),
        "auc_ovr": float(wide_sum["auc_ovr"]),
        "auc_mel": float(wide_sum["auc_mel"]),
        "ece": float(wide_sum["ece"]),
    }


def run_all_ablations(
    runs_dir: str | Path = "runs",
    fig_dir: str | Path = "figures",
    data_path: Optional[str] = None,
    epochs: int = 40,
    num_workers: int = 4,
    seed: int = 0,
) -> Dict[str, Any]:
    """Run all three mandatory §4.8 ablations plus §4.2 widened MLP."""
    runs_p = Path(runs_dir)
    fig_p = Path(fig_dir)
    summary = {
        "data_curve": run_data_curve(runs_p, fig_p, data_path, epochs, num_workers, seed),
        "pos_embed": run_pos_embed_ablation(runs_p, fig_p, data_path, epochs, num_workers, seed),
        "mask_probe": run_mask_probe(runs_p, fig_p, data_path, epochs, num_workers, seed),
        "mlp_wide_512": run_widened_mlp(runs_p, data_path, epochs, num_workers, seed),
    }
    out_json = runs_p / "ablations" / "ablations_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[ablations] Saved summary to {out_json}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Assignment 5 ablations.")
    parser.add_argument("--runs_dir", type=str, default="runs")
    parser.add_argument("--fig_dir", type=str, default="figures")
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    run_all_ablations(
        runs_dir=args.runs_dir,
        fig_dir=args.fig_dir,
        data_path=args.data,
        epochs=args.epochs,
        num_workers=args.num_workers,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
