"""Training script for Assignment 5 (Parts A, B, C).

Implements the exact §2.3 / §4.1 / §4.5 training protocol:
- AdamW (lr=1e-3, weight_decay=0.05)
- 3-epoch linear warmup + cosine decay to 0 (stepped per batch)
- batch_size=128, epochs=40, CrossEntropyLoss(label_smoothing=0.1)
- GPU AMP enabled, CPU AMP disabled
- Best checkpoint selected by validation macro-F1
- Saves best.pt (self-contained) and log.csv
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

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

from data import (
    CLASSES,
    MEAN,
    MEL_INDEX,
    STD,
    get_nested_subset_indices,
    load_arrays,
    make_loaders,
    set_seed,
)
from models import build_model, count_parameters, default_model_cfg


def compute_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error with n_bins equal-width bins."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece_val = 0.0
    for i in range(n_bins):
        if i == 0:
            mask = (conf >= edges[i]) & (conf <= edges[i + 1])
        else:
            mask = (conf > edges[i]) & (conf <= edges[i + 1])
        if mask.any():
            ece_val += float(mask.mean()) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece_val)


def compute_metrics(probs: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """Compute all six required classification metrics plus confusion matrix."""
    pred = probs.argmax(axis=1)
    labels = list(range(len(CLASSES)))
    return {
        "acc": float((pred == y).mean()),
        "bacc": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
        "per_class_recall": recall_score(y, pred, average=None, labels=labels, zero_division=0).tolist(),
        "per_class_f1": f1_score(y, pred, average=None, labels=labels, zero_division=0).tolist(),
        "auc_ovr": float(roc_auc_score(y, probs, multi_class="ovr", average="macro", labels=labels)),
        "auc_mel": float(roc_auc_score((y == MEL_INDEX).astype(int), probs[:, MEL_INDEX])),
        "ece": compute_ece(probs, y, n_bins=15),
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
    }


@torch.no_grad()
def evaluate_probs(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run eval-mode inference and return (probs, targets)."""
    model.eval()
    all_probs, all_y = [], []
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True)).float()
        all_probs.append(F.softmax(logits, dim=1).cpu())
        all_y.append(y)
    return torch.cat(all_probs, dim=0).numpy(), torch.cat(all_y, dim=0).numpy()


def cpu_peak_mb() -> float:
    """Main process peak resident memory since startup, excluding workers."""
    import sys
    if sys.platform == "win32":
        import ctypes as ct
        from ctypes import wintypes
        class Counters(ct.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD),
                        ("peak", ct.c_size_t), ("rest", ct.c_size_t * 7)]
        info = Counters()
        if not ct.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(-1), ct.byref(info), ct.sizeof(info)):
            raise ct.WinError()
        return info.peak / 2**20
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == "darwin" else 1024)


def train_one_run(
    model_name: str,
    seed: int,
    out_dir: Path,
    data_path: Optional[str] = None,
    epochs: int = 40,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 0.05,
    label_smoothing: float = 0.1,
    warmup_epochs: int = 3,
    num_workers: int = 4,
    hidden: Optional[int] = None,
    freeze_pos_embed: bool = False,
    mask_mode: Optional[str] = None,
    subset_frac: float = 1.0,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Train a single model/seed run, saving best.pt, log.csv, and train_summary.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)

    arrays = load_arrays(data_path)
    subset_indices = None
    if subset_frac < 1.0:
        subset_indices = get_nested_subset_indices(len(arrays["train_y"]), subset_frac, seed=seed)

    train_loader, val_loader, test_loader = make_loaders(
        arrays,
        batch_size=batch_size,
        eval_batch_size=256,
        num_workers=num_workers,
        pin_memory=True,
        mean=MEAN,
        std=STD,
        mask_mode=mask_mode,
        subset_indices=subset_indices,
    )

    overrides: Dict[str, Any] = {}
    if model_name == "mlp" and hidden is not None:
        overrides["hidden"] = hidden
    if model_name == "vit":
        overrides["freeze_pos_embed"] = freeze_pos_embed

    model_cfg = default_model_cfg(model_name, **overrides)
    model = build_model(model_name, model_cfg).to(device)
    n_params = count_parameters(model)

    if not quiet:
        print(
            f"[train] model={model_name} params={n_params / 1e6:.3f}M "
            f"seed={seed} epochs={epochs} device={device} out={out_dir}",
            flush=True,
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = max(len(train_loader) * epochs, 1)
    warmup_steps = len(train_loader) * warmup_epochs

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val_f1 = -1.0
    best_epoch = 0
    best_state = None

    log_path = out_dir / "log.csv"
    t_start = time.time()
    epoch_times = []

    with open(log_path, "w", newline="", encoding="utf-8") as f_log:
        writer = csv.writer(f_log)
        writer.writerow(["epoch", "train_loss", "val_acc", "val_macro_f1", "lr", "seconds"])

        for ep in range(1, epochs + 1):
            ep_t0 = time.time()
            model.train()
            running_loss = 0.0
            n_seen = 0

            for x, y in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    loss = criterion(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                running_loss += loss.item() * y.size(0)
                n_seen += y.size(0)

            train_loss = running_loss / max(n_seen, 1)
            val_probs, val_y = evaluate_probs(model, val_loader, device)
            val_pred = val_probs.argmax(axis=1)
            val_acc = float((val_pred == val_y).mean())
            val_f1 = float(
                f1_score(val_y, val_pred, average="macro", labels=list(range(len(CLASSES))), zero_division=0)
            )
            current_lr = float(optimizer.param_groups[0]["lr"])
            ep_sec = time.time() - ep_t0
            epoch_times.append(ep_sec)

            writer.writerow([
                ep,
                f"{train_loss:.6f}",
                f"{val_acc:.6f}",
                f"{val_f1:.6f}",
                f"{current_lr:.8f}",
                f"{ep_sec:.3f}",
            ])

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_epoch = ep
                best_state = copy.deepcopy(model.state_dict())

            if not quiet and (ep == 1 or ep % 5 == 0 or ep == epochs):
                print(
                    f"  epoch {ep:02d}/{epochs}  loss={train_loss:.4f}  "
                    f"val_acc={val_acc:.4f}  val_macro_f1={val_f1:.4f}  "
                    f"elapsed={time.time() - t_start:.1f}s",
                    flush=True,
                )

    total_seconds = time.time() - t_start
    peak_mem_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
        if device.type == "cuda"
        else cpu_peak_mb()
    )

    assert best_state is not None
    model.load_state_dict(best_state)
    test_probs, test_y = evaluate_probs(model, test_loader, device)
    test_metrics = compute_metrics(test_probs, test_y)

    ckpt_path = out_dir / "best.pt"
    checkpoint = {
        "state_dict": best_state,
        "model_name": model_name,
        "model_cfg": model_cfg,
        "classes": list(CLASSES),
        "mean": list(MEAN),
        "std": list(STD),
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "num_params": n_params,
        "train_seconds": total_seconds,
        "sec_per_epoch": float(np.mean(epoch_times)),
        "peak_memory_mb": peak_mem_mb,
        "device": str(device),
        "mask_mode": mask_mode,
        "subset_frac": subset_frac,
        "protocol": {
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "label_smoothing": label_smoothing,
            "warmup_epochs": warmup_epochs,
            "num_workers": num_workers,
        },
    }
    torch.save(checkpoint, ckpt_path)

    summary = {
        "model": model_name,
        "seed": seed,
        "params": n_params,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_f1,
        "seconds": total_seconds,
        "sec_per_epoch": float(np.mean(epoch_times)),
        "peak_memory_mb": peak_mem_mb,
        "device": str(device),
        "ckpt_path": str(ckpt_path),
        **test_metrics,
    }
    with open(out_dir / "train_summary.json", "w", encoding="utf-8") as f_sum:
        json.dump(summary, f_sum, indent=2)

    if not quiet:
        print(
            f"[done] {model_name} s{seed}: acc={test_metrics['acc']:.4f} "
            f"bacc={test_metrics['bacc']:.4f} macro_f1={test_metrics['macro_f1']:.4f} "
            f"auc_ovr={test_metrics['auc_ovr']:.4f} auc_mel={test_metrics['auc_mel']:.4f} "
            f"ece={test_metrics['ece']:.4f} ({total_seconds:.1f}s)",
            flush=True,
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MLP / CNN / ViT on DermaMNIST.")
    parser.add_argument("--model", choices=["mlp", "cnn", "vit"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--data", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--label_smoothing", type=float, default=0.1)
    parser.add_argument("--warmup_epochs", type=int, default=3)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=None, help="MLP hidden width (256 or 512)")
    parser.add_argument("--freeze_pos_embed", action="store_true", help="Zero and freeze ViT pos_embed")
    parser.add_argument("--mask_mode", choices=["border_only", "center_only"], default=None)
    parser.add_argument("--subset_frac", type=float, default=1.0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else Path("runs") / f"{args.model}_s{args.seed}"
    train_one_run(
        model_name=args.model,
        seed=args.seed,
        out_dir=out_dir,
        data_path=args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        warmup_epochs=args.warmup_epochs,
        num_workers=args.num_workers,
        hidden=args.hidden,
        freeze_pos_embed=args.freeze_pos_embed,
        mask_mode=args.mask_mode,
        subset_frac=args.subset_frac,
    )


if __name__ == "__main__":
    main()
