"""Attribution heatmaps from scratch (Part E): CNN Grad-CAM & ViT Attention Rollout.

Implements:
- CNN Grad-CAM using register_forward_hook + tensor.register_hook (no external libs)
  with both required §4.7(a) self-checks.
- ViT Attention Rollout (Abnar & Zuidema, 2020) from scratch.
- 12+ triplet figures (6 CNN + 6 ViT covering correct-high, correct-low, incorrect)
  using a consistent per-image min-max [0, 1] normalization, plus a side-by-side
  CNN vs ViT 7x7 cell comparison figure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from data import CLASSES, load_arrays
from infer import load_checkpoint


def normalize_minmax(arr: np.ndarray) -> np.ndarray:
    """Normalize a 2D map to [0, 1] using per-image min-max scaling."""
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


def upsample_28(grid_7x7: np.ndarray) -> np.ndarray:
    """Bilinearly upsample a 7x7 attribution map to 28x28 and min-max normalize to [0, 1]."""
    t = torch.tensor(grid_7x7, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    up = F.interpolate(t, size=(28, 28), mode="bilinear", align_corners=False)[0, 0].numpy()
    return normalize_minmax(up)


def compute_gradcam(
    model: nn.Module,
    x: torch.Tensor,
    target_class: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute CNN Grad-CAM via register_forward_hook + tensor.register_hook (§4.7a).

    Args:
        model: SmallCNN in eval mode.
        x: Input tensor of shape (1, 3, 28, 28) on the model's device.
        target_class: Class index c; defaults to predicted argmax.

    Returns:
        Dict with 'cam_7x7', 'raw_7x7' (pre-ReLU), 'cam_28x28', 'pred', 'conf', 'target_class'.
    """
    model.eval()
    activations: Dict[str, torch.Tensor] = {}
    gradients: Dict[str, torch.Tensor] = {}

    target_layer = model.get_target_layer()  # type: ignore[attr-defined]

    def fwd_hook(_module: nn.Module, _inp: Any, out: torch.Tensor) -> None:
        activations["A"] = out
        out.register_hook(lambda grad: gradients.__setitem__("dA", grad))

    handle = target_layer.register_forward_hook(fwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        probs = F.softmax(logits.detach().float(), dim=1)[0]
        pred = int(probs.argmax().item())
        conf = float(probs[pred].item())
        c = pred if target_class is None else int(target_class)

        score = logits[0, c]
        score.backward()

        act = activations["A"].detach()[0]      # (K, 7, 7)
        grad = gradients["dA"].detach()[0]      # (K, 7, 7)
        alpha = grad.mean(dim=(1, 2))           # (K,) = (1/49) * sum_{i,j} d(y^c)/dA^k_{ij}
        raw_cam = (alpha[:, None, None] * act).sum(dim=0)  # (7, 7) pre-ReLU
        cam = F.relu(raw_cam)                   # (7, 7) non-negative
    finally:
        handle.remove()

    raw_np = raw_cam.cpu().numpy()
    cam_np = cam.cpu().numpy()
    return {
        "raw_7x7": raw_np,
        "cam_7x7": cam_np,
        "cam_7x7_norm": normalize_minmax(cam_np),
        "cam_28x28": upsample_28(cam_np),
        "pred": pred,
        "conf": conf,
        "target_class": c,
    }


def run_gradcam_self_checks(
    model: nn.Module,
    sample_x: torch.Tensor,
    device: torch.device,
) -> Dict[str, Any]:
    """Run the two mandatory Grad-CAM self-checks (§4.7a)."""
    res = compute_gradcam(model, sample_x.to(device))
    raw = res["raw_7x7"]
    cam = res["cam_7x7"]
    expected_relu = np.maximum(raw, 0.0)
    max_relu_diff = float(np.max(np.abs(cam - expected_relu)))
    frac_positive = float((raw > 0.0).mean())

    zero_x = torch.zeros((1, 3, 28, 28), dtype=torch.float32, device=device)
    zero_res = compute_gradcam(model, zero_x)
    zero_cam = zero_res["cam_7x7"]
    zero_std = float(np.std(zero_cam))
    zero_range = float(np.max(zero_cam) - np.min(zero_cam))

    return {
        "relu_relation_max_abs_diff": max_relu_diff,
        "raw_cam_positive_fraction": frac_positive,
        "zero_input_cam_std": zero_std,
        "zero_input_cam_range": zero_range,
        "zero_input_cam_max": float(np.max(zero_cam)),
        "passed": bool(max_relu_diff < 1e-6 and zero_std < 1e-2),
    }


@torch.no_grad()
def compute_attention_rollout(
    model: nn.Module,
    x: torch.Tensor,
) -> Dict[str, Any]:
    """Compute ViT Attention Rollout (Abnar & Zuidema, 2020) from scratch (§4.7b).

    A_hat^(l) = 0.5 * A_avg^(l) + 0.5 * I
    Rollout = A_hat^(L) @ A_hat^(L-1) @ ... @ A_hat^(1)
    Take Rollout[0, 1:] -> 7x7 -> bilinear upsample to 28x28 -> min-max [0, 1].
    """
    model.eval()
    logits, attns = model(x, return_attention=True)
    probs = F.softmax(logits.float(), dim=1)[0]
    pred = int(probs.argmax().item())
    conf = float(probs[pred].item())

    num_tokens = attns[0].shape[-1]
    eye = torch.eye(num_tokens, device=x.device, dtype=torch.float32).unsqueeze(0)
    rollout = eye.clone()

    for attn_l in attns:
        # attn_l: (B, heads, 50, 50) -> head average (B, 50, 50)
        a_avg = attn_l.float().mean(dim=1)
        a_hat = 0.5 * a_avg + 0.5 * eye
        a_hat = a_hat / a_hat.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        rollout = torch.bmm(a_hat, rollout)

    cls_to_patches = rollout[0, 0, 1:]  # (49,)
    grid_size = int(round(cls_to_patches.numel() ** 0.5))
    grid = cls_to_patches.reshape(grid_size, grid_size).cpu().numpy()

    return {
        "rollout_7x7": grid,
        "rollout_7x7_norm": normalize_minmax(grid),
        "rollout_28x28": upsample_28(grid),
        "pred": pred,
        "conf": conf,
    }


def select_six_cases(
    preds: np.ndarray,
    confs: np.ndarray,
    targets: np.ndarray,
) -> List[Tuple[str, int]]:
    """Select 6 indices: 2 correct-high-conf, 2 correct-low-conf, 2 incorrect."""
    correct_idx = np.where(preds == targets)[0]
    wrong_idx = np.where(preds != targets)[0]

    correct_sorted = correct_idx[np.argsort(-confs[correct_idx])]
    wrong_sorted = wrong_idx[np.argsort(-confs[wrong_idx])]

    selected: List[Tuple[str, int]] = []
    # 2 correct & high confidence
    for idx in correct_sorted[:2]:
        selected.append(("correct_high", int(idx)))
    # 2 correct & low confidence
    for idx in correct_sorted[-2:][::-1]:
        selected.append(("correct_low", int(idx)))
    # 2 incorrect (prefer high-confidence mistakes if available)
    for idx in wrong_sorted[:2]:
        selected.append(("incorrect", int(idx)))
    return selected


def plot_triplet(
    img_uint8: np.ndarray,
    heatmap_28: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    """Plot 3-panel attribution figure: original, heatmap+colorbar, 0.4-alpha overlay."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.2))

    axes[0].imshow(img_uint8)
    axes[0].set_title("Original (28x28)")
    axes[0].axis("off")

    im = axes[1].imshow(heatmap_28, cmap="jet", vmin=0.0, vmax=1.0)
    axes[1].set_title("Heatmap [0,1] min-max")
    axes[1].axis("off")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(img_uint8)
    axes[2].imshow(heatmap_28, cmap="jet", alpha=0.4, vmin=0.0, vmax=1.0)
    axes[2].set_title("Overlay (alpha=0.4)")
    axes[2].axis("off")

    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_cnn_vs_vit_comparison(
    images_uint8: List[np.ndarray],
    row_labels: List[str],
    cnn_overlays: List[np.ndarray],
    cnn_grids: List[np.ndarray],
    vit_overlays: List[np.ndarray],
    vit_grids: List[np.ndarray],
    out_path: Path,
) -> None:
    """Plot side-by-side CNN Grad-CAM vs ViT Rollout comparison (like example_attribution.png)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = len(images_uint8)
    fig, axes = plt.subplots(n_rows, 5, figsize=(11.5, 2.4 * n_rows), squeeze=False)
    col_titles = [
        "Input 28x28",
        "CNN Grad-CAM",
        "CNN Grad-CAM (7x7)",
        "ViT Rollout",
        "ViT Rollout (7x7)",
    ]

    last_im = None
    for r in range(n_rows):
        axes[r, 0].imshow(images_uint8[r])
        axes[r, 0].set_ylabel(row_labels[r], fontsize=9)
        axes[r, 0].set_xticks([])
        axes[r, 0].set_yticks([])

        axes[r, 1].imshow(images_uint8[r])
        axes[r, 1].imshow(cnn_overlays[r], cmap="jet", alpha=0.4, vmin=0.0, vmax=1.0)
        axes[r, 1].axis("off")

        last_im = axes[r, 2].imshow(cnn_grids[r], cmap="jet", vmin=0.0, vmax=1.0, interpolation="nearest")
        axes[r, 2].axis("off")

        axes[r, 3].imshow(images_uint8[r])
        axes[r, 3].imshow(vit_overlays[r], cmap="jet", alpha=0.4, vmin=0.0, vmax=1.0)
        axes[r, 3].axis("off")

        axes[r, 4].imshow(vit_grids[r], cmap="jet", vmin=0.0, vmax=1.0, interpolation="nearest")
        axes[r, 4].axis("off")

    for c, ct in enumerate(col_titles):
        axes[0, c].set_title(ct, fontsize=9)

    fig.suptitle("CNN Grad-CAM vs. ViT Attention Rollout (per-image min-max [0, 1])", fontsize=11)
    fig.tight_layout(rect=[0, 0, 0.93, 0.96])
    if last_im is not None:
        cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7])
        fig.colorbar(last_im, cax=cbar_ax, label="normalized attribution")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_explain(
    cnn_ckpt: str | Path,
    vit_ckpt: str | Path,
    out_dir: str | Path = "figures/attribution",
    data_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate 12+ triplet figures, CNN vs ViT grid comparison, and Grad-CAM self-checks."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cnn_model, cnn_meta = load_checkpoint(cnn_ckpt, device)
    vit_model, vit_meta = load_checkpoint(vit_ckpt, device)
    classes = list(cnn_meta.get("classes", CLASSES))
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(cnn_meta["mean"], cnn_meta["std"]),
    ])

    arrays = load_arrays(data_path)
    test_x, test_y = arrays["test_x"], arrays["test_y"]

    def get_preds(model: nn.Module) -> Tuple[np.ndarray, np.ndarray]:
        model.eval()
        all_p = []
        with torch.no_grad():
            for start in range(0, len(test_x), 256):
                batch = torch.stack([tf(Image.fromarray(img)) for img in test_x[start:start + 256]]).to(device)
                all_p.append(F.softmax(model(batch).float(), dim=1).cpu().numpy())
        probs = np.concatenate(all_p, axis=0)
        return probs.argmax(axis=1), probs.max(axis=1)

    cnn_preds, cnn_confs = get_preds(cnn_model)
    vit_preds, vit_confs = get_preds(vit_model)

    # Mandatory Grad-CAM self-checks on test image 0
    x0 = tf(Image.fromarray(test_x[0])).unsqueeze(0)
    self_checks = run_gradcam_self_checks(cnn_model, x0, device)

    cnn_cases = select_six_cases(cnn_preds, cnn_confs, test_y)
    vit_cases = select_six_cases(vit_preds, vit_confs, test_y)

    summary: Dict[str, Any] = {
        "normalization": "per-image min-max to [0, 1]",
        "gradcam_self_checks": self_checks,
        "cnn_triplets": [],
        "vit_triplets": [],
    }

    for i, (cat, idx) in enumerate(cnn_cases, start=1):
        x = tf(Image.fromarray(test_x[idx])).unsqueeze(0).to(device)
        res = compute_gradcam(cnn_model, x)
        fname = out_dir / f"cnn_{i:02d}_{cat}_idx{idx}.png"
        title = (
            f"CNN Grad-CAM | idx={idx} ({cat}) | "
            f"true={classes[test_y[idx]]}, pred={classes[res['pred']]} ({res['conf']:.3f})"
        )
        plot_triplet(test_x[idx], res["cam_28x28"], title, fname)
        summary["cnn_triplets"].append({
            "file": str(fname),
            "category": cat,
            "index": idx,
            "true": classes[test_y[idx]],
            "pred": classes[res["pred"]],
            "confidence": res["conf"],
        })

    for i, (cat, idx) in enumerate(vit_cases, start=1):
        x = tf(Image.fromarray(test_x[idx])).unsqueeze(0).to(device)
        res = compute_attention_rollout(vit_model, x)
        fname = out_dir / f"vit_{i:02d}_{cat}_idx{idx}.png"
        title = (
            f"ViT Rollout | idx={idx} ({cat}) | "
            f"true={classes[test_y[idx]]}, pred={classes[res['pred']]} ({res['conf']:.3f})"
        )
        plot_triplet(test_x[idx], res["rollout_28x28"], title, fname)
        summary["vit_triplets"].append({
            "file": str(fname),
            "category": cat,
            "index": idx,
            "true": classes[test_y[idx]],
            "pred": classes[res["pred"]],
            "confidence": res["conf"],
        })

    # Side-by-side comparison on 3 representative classes: mel, bcc, nv
    compare_indices = []
    for target_cls_name in ("mel", "bcc", "nv"):
        cls_id = classes.index(target_cls_name)
        matches = np.where(test_y == cls_id)[0]
        if len(matches) > 0:
            compare_indices.append(int(matches[0]))

    imgs, labels, c_ov, c_gr, v_ov, v_gr = [], [], [], [], [], []
    for idx in compare_indices:
        x = tf(Image.fromarray(test_x[idx])).unsqueeze(0).to(device)
        c_res = compute_gradcam(cnn_model, x)
        v_res = compute_attention_rollout(vit_model, x)
        imgs.append(test_x[idx])
        labels.append(
            f"idx={idx}\ntrue={classes[test_y[idx]]}\nCNN:{classes[c_res['pred']]}\nViT:{classes[v_res['pred']]}"
        )
        c_ov.append(c_res["cam_28x28"])
        c_gr.append(c_res["cam_7x7_norm"])
        v_ov.append(v_res["rollout_28x28"])
        v_gr.append(v_res["rollout_7x7_norm"])

    cmp_path = out_dir / "cnn_vs_vit_comparison.png"
    plot_cnn_vs_vit_comparison(imgs, labels, c_ov, c_gr, v_ov, v_gr, cmp_path)
    summary["comparison_figure"] = str(cmp_path)

    with open(out_dir / "explain_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[explain] Generated {len(summary['cnn_triplets'])} CNN + "
        f"{len(summary['vit_triplets'])} ViT triplets and comparison grid in {out_dir}. "
        f"Grad-CAM self-check passed={self_checks['passed']} "
        f"(relu_diff={self_checks['relu_relation_max_abs_diff']:.2e}, "
        f"zero_std={self_checks['zero_input_cam_std']:.2e})"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM and ViT Rollout heatmaps.")
    parser.add_argument("--cnn_ckpt", type=str, required=True)
    parser.add_argument("--vit_ckpt", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="figures/attribution")
    parser.add_argument("--data", type=str, default=None)
    args = parser.parse_args()

    run_explain(
        cnn_ckpt=args.cnn_ckpt,
        vit_ckpt=args.vit_ckpt,
        out_dir=args.out_dir,
        data_path=args.data,
    )


if __name__ == "__main__":
    main()
