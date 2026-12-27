"""Standalone inference, calibration, and selective prediction pipeline (Part D).

IMPORTANT (handout §4.1 & §4.6):
This module does NOT import train.py or any training globals. It reconstructs
the model, normalization statistics, and class ordering solely from best.pt.

Usage:
    python infer.py --ckpt runs/cnn_s0/best.pt --split test --out preds/cnn_s0.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)

from data import CLASSES, MEL_INDEX, load_arrays, make_eval_loader
from models import build_model


def load_checkpoint(ckpt_path: str | Path, device: torch.device) -> Tuple[nn.Module, Dict[str, Any]]:
    """Rebuild model in eval mode strictly from checkpoint metadata."""
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = build_model(ckpt["model_name"], ckpt["model_cfg"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Run deterministic eval-mode inference and return (logits, labels, throughput_img_s)."""
    model.eval()
    logits_list: List[torch.Tensor] = []
    y_list: List[torch.Tensor] = []

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        out = model(x).float()
        logits_list.append(out.cpu())
        y_list.append(y)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = max(time.perf_counter() - t0, 1e-9)

    logits = torch.cat(logits_list, dim=0).numpy()
    targets = torch.cat(y_list, dim=0).numpy()
    throughput = float(len(targets) / elapsed)
    return logits, targets, throughput


def logits_to_probs(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax with optional temperature scaling."""
    scaled = logits.astype(np.float64) / float(temperature)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp_s = np.exp(scaled)
    return (exp_s / exp_s.sum(axis=1, keepdims=True)).astype(np.float64)


def compute_ece_details(
    probs: np.ndarray,
    y: np.ndarray,
    n_bins: int = 15,
) -> Dict[str, Any]:
    """Compute ECE and per-bin accuracy/confidence for reliability diagrams (§4.6.1)."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    bin_acc: List[Optional[float]] = []
    bin_conf: List[Optional[float]] = []
    bin_counts: List[int] = []
    ece_val = 0.0
    n_total = len(y)

    for i in range(n_bins):
        if i == 0:
            mask = (conf >= edges[i]) & (conf <= edges[i + 1])
        else:
            mask = (conf > edges[i]) & (conf <= edges[i + 1])
        cnt = int(mask.sum())
        bin_counts.append(cnt)
        if cnt > 0:
            a_b = float(acc[mask].mean())
            c_b = float(conf[mask].mean())
            bin_acc.append(a_b)
            bin_conf.append(c_b)
            ece_val += (cnt / n_total) * abs(a_b - c_b)
        else:
            bin_acc.append(None)
            bin_conf.append(None)

    mean_conf = float(conf.mean())
    mean_acc = float(acc.mean())
    return {
        "ece": float(ece_val),
        "n_bins": n_bins,
        "edges": edges.tolist(),
        "bin_acc": bin_acc,
        "bin_conf": bin_conf,
        "bin_counts": bin_counts,
        "mean_conf": mean_conf,
        "mean_acc": mean_acc,
        "overconfident": bool(mean_conf > mean_acc),
    }


def fit_temperature(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    """Fit a single positive scalar temperature T on validation logits by minimizing NLL."""
    logits_t = torch.tensor(val_logits, dtype=torch.float64)
    y_t = torch.tensor(val_y, dtype=torch.long)
    log_temp = torch.zeros(1, dtype=torch.float64, requires_grad=True)

    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=100)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=1e-3, max=100.0)
        loss = F.cross_entropy(logits_t / temp, y_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temp).clamp(min=1e-3, max=100.0).item())


def compute_mel_binary_metrics(
    probs: np.ndarray,
    y: np.ndarray,
    thresholds: Tuple[float, ...] = (0.5, 0.2),
) -> Dict[str, Any]:
    """Compute melanoma-vs-rest binary AUC, sensitivity, and specificity (§3.2)."""
    y_bin = (y == MEL_INDEX).astype(int)
    p_mel = probs[:, MEL_INDEX]
    res: Dict[str, Any] = {
        "auc_mel": float(roc_auc_score(y_bin, p_mel)),
        "thresholds": {},
    }
    for thr in thresholds:
        pred_bin = (p_mel >= thr).astype(int)
        tp = int(((pred_bin == 1) & (y_bin == 1)).sum())
        fn = int(((pred_bin == 0) & (y_bin == 1)).sum())
        tn = int(((pred_bin == 0) & (y_bin == 0)).sum())
        fp = int(((pred_bin == 1) & (y_bin == 0)).sum())
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        res["thresholds"][str(thr)] = {
            "sensitivity": float(sens),
            "specificity": float(spec),
            "tp": tp,
            "fn": fn,
            "tn": tn,
            "fp": fp,
        }
    return res


def compute_risk_coverage(probs: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """Sort by confidence descending and compute risk-coverage curve (§4.6.2)."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    errors = (pred != y).astype(np.float64)

    order = np.argsort(-conf, kind="mergesort")
    sorted_err = errors[order]
    n = len(y)
    k = np.arange(1, n + 1)
    coverages = k / n
    risks = np.cumsum(sorted_err) / k

    # Max coverage where error rate <= 10%
    valid_10 = coverages[risks <= 0.10]
    max_cov_at_10pct = float(valid_10.max()) if len(valid_10) > 0 else 0.0

    # Risk at 80% coverage (referenced in discussion Q3)
    idx_80 = min(int(round(0.80 * n)) - 1, n - 1)
    risk_at_80pct = float(risks[max(idx_80, 0)])

    # Subsample ~100 points for compact JSON serialization
    sample_idx = np.unique(np.linspace(0, n - 1, min(100, n), dtype=int))
    return {
        "coverages": coverages[sample_idx].tolist(),
        "risks": risks[sample_idx].tolist(),
        "max_coverage_at_10pct_error": max_cov_at_10pct,
        "risk_at_80pct_coverage": risk_at_80pct,
    }


def compute_full_metrics(
    probs: np.ndarray,
    y: np.ndarray,
    classes: List[str],
    throughput: float,
    device_str: str,
) -> Dict[str, Any]:
    """Compute metrics matching §2.4 + §3.2 + §4.6."""
    pred = probs.argmax(axis=1)
    labels = list(range(len(classes)))
    ece_info = compute_ece_details(probs, y, n_bins=15)
    return {
        "acc": float((pred == y).mean()),
        "bacc": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
        "per_class_recall": recall_score(y, pred, average=None, labels=labels, zero_division=0).tolist(),
        "per_class_f1": f1_score(y, pred, average=None, labels=labels, zero_division=0).tolist(),
        "auc_ovr": float(roc_auc_score(y, probs, multi_class="ovr", average="macro", labels=labels)),
        "auc_mel": float(roc_auc_score((y == MEL_INDEX).astype(int), probs[:, MEL_INDEX])),
        "ece": ece_info["ece"],
        "ece_details": ece_info,
        "mel_binary": compute_mel_binary_metrics(probs, y),
        "risk_coverage": compute_risk_coverage(probs, y),
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
        "throughput_imgs_per_sec": throughput,
        "device": device_str,
    }


def write_predictions_csv(
    probs: np.ndarray,
    classes: List[str],
    out_csv: Path,
) -> None:
    """Write predictions CSV with the exact §4.6 fixed column schema."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    header = ["index"] + [f"prob_{c}" for c in classes] + ["pred", "confidence"]
    preds = probs.argmax(axis=1)
    confs = probs.max(axis=1)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(len(probs)):
            row = [i] + [f"{p:.8f}" for p in probs[i]] + [int(preds[i]), f"{confs[i]:.8f}"]
            writer.writerow(row)


def plot_reliability_comparison(
    models_ece: Dict[str, Dict[str, Any]],
    out_path: Path,
    title: str = "Reliability Diagram (15 bins)",
) -> None:
    """Plot reliability diagrams for one or more models."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(models_ece)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4.2), squeeze=False)
    for ax, (name, info) in zip(axes[0], models_ece.items()):
        edges = np.array(info["edges"])
        centers = 0.5 * (edges[:-1] + edges[1:])
        width = edges[1] - edges[0]
        accs = [a if a is not None else 0.0 for a in info["bin_acc"]]
        ax.bar(centers, accs, width=width * 0.9, alpha=0.75, edgecolor="black", label="Accuracy")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"{name}\nECE={info['ece']:.4f}")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_risk_coverage_comparison(
    models_rc: Dict[str, Dict[str, Any]],
    out_path: Path,
    title: str = "Risk-Coverage Curve (Selective Prediction)",
) -> None:
    """Plot risk-coverage curves for one or more models."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    for name, rc in models_rc.items():
        cov = rc["coverages"]
        risk = rc["risks"]
        max_c = rc["max_coverage_at_10pct_error"]
        ax.plot(cov, risk, linewidth=2.0, label=f"{name} (cov@10%={max_c:.2f})")
    ax.axhline(0.10, color="red", linestyle="--", linewidth=1.0, label="10% error threshold")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.35)
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Error Rate (Risk)")
    ax.set_title(title)
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_inference(
    ckpt_path: str | Path,
    split: str = "test",
    out_csv: Optional[str | Path] = None,
    metrics_out: Optional[str | Path] = None,
    data_path: Optional[str] = None,
    batch_size: int = 256,
    fit_temp: bool = True,
) -> Dict[str, Any]:
    """Run standalone inference from a checkpoint and return metrics dictionary."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(ckpt_path, device)
    classes = list(ckpt.get("classes", CLASSES))
    mean = ckpt["mean"]
    std = ckpt["std"]
    mask_mode = ckpt.get("mask_mode", None)

    arrays = load_arrays(data_path)
    loader = make_eval_loader(
        arrays[f"{split}_x"],
        arrays[f"{split}_y"],
        batch_size=batch_size,
        num_workers=0,
        mean=mean,
        std=std,
        mask_mode=mask_mode,
    )

    logits, targets, throughput = predict_logits(model, loader, device)
    probs = logits_to_probs(logits, temperature=1.0)

    if out_csv is not None:
        write_predictions_csv(probs, classes, Path(out_csv))

    metrics = compute_full_metrics(probs, targets, classes, throughput, str(device))
    metrics["model"] = ckpt["model_name"]
    metrics["seed"] = ckpt.get("seed", None)
    metrics["split"] = split
    metrics["training_device"] = ckpt.get("device")
    metrics["training_num_workers"] = ckpt.get("protocol", {}).get("num_workers")
    metrics["training_epochs"] = ckpt.get("protocol", {}).get("epochs")
    metrics["ckpt"] = Path(ckpt_path).name

    if fit_temp and split == "test":
        val_loader = make_eval_loader(
            arrays["val_x"],
            arrays["val_y"],
            batch_size=batch_size,
            num_workers=0,
            mean=mean,
            std=std,
            mask_mode=mask_mode,
        )
        val_logits, val_y, _ = predict_logits(model, val_loader, device)
        temp = fit_temperature(val_logits, val_y)
        cal_probs = logits_to_probs(logits, temperature=temp)
        cal_ece = compute_ece_details(cal_probs, targets, n_bins=15)
        metrics["temperature"] = temp
        metrics["ece_after_temp"] = cal_ece["ece"]
        metrics["ece_after_temp_details"] = cal_ece

    if metrics_out is None and out_csv is not None:
        metrics_out = Path(out_csv).with_suffix(".metrics.json")
    if metrics_out is not None:
        m_path = Path(metrics_out)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        with open(m_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone inference for Assignment 5.")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to best.pt checkpoint")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--out", type=str, required=True, help="Output predictions CSV path")
    parser.add_argument("--metrics_out", type=str, default=None, help="Output metrics JSON path")
    parser.add_argument("--data", type=str, default=None, help="Path to dermamnist_28.npz")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--no_temp", action="store_true", help="Skip validation temperature scaling")
    args = parser.parse_args()

    res = run_inference(
        ckpt_path=args.ckpt,
        split=args.split,
        out_csv=args.out,
        metrics_out=args.metrics_out,
        data_path=args.data,
        batch_size=args.batch_size,
        fit_temp=not args.no_temp,
    )
    print(
        f"[infer] {res['model']} ({args.split}): acc={res['acc']:.4f} "
        f"bacc={res['bacc']:.4f} macro_f1={res['macro_f1']:.4f} "
        f"auc_ovr={res['auc_ovr']:.4f} auc_mel={res['auc_mel']:.4f} "
        f"ece={res['ece']:.4f} "
        + (f"ece_T={res['ece_after_temp']:.4f} (T={res['temperature']:.3f}) " if "temperature" in res else "")
        + f"throughput={res['throughput_imgs_per_sec']:.1f} img/s ({res['device']})"
    )


if __name__ == "__main__":
    main()
