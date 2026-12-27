"""Data loading, preprocessing, augmentation, and reproducibility utilities."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

CLASSES: Tuple[str, ...] = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
CLASS_NAMES_ZH: Tuple[str, ...] = (
    "光化性角化病",
    "基底细胞癌",
    "良性角化病",
    "皮肤纤维瘤",
    "黑色素瘤",
    "黑色素细胞痣",
    "血管性病变",
)
MEL_INDEX: int = 4

# Per-channel statistics computed strictly on the 7007 training images (0-1 scale).
MEAN: Tuple[float, float, float] = (0.7631, 0.5381, 0.5614)
STD: Tuple[float, float, float] = (0.1366, 0.1543, 0.1692)


def resolve_data_path(data_path: Optional[str] = None) -> Path:
    """Resolve the path to dermamnist_28.npz across common repo layouts."""
    if data_path:
        p = Path(data_path)
        if p.is_file():
            return p.resolve()
        raise FileNotFoundError(f"Data file not found: {data_path}")

    here = Path(__file__).resolve().parent
    candidates = [
        Path("assignment5-data/dermamnist_28.npz"),
        Path("BME1322-Assignment-5-2026F/assignment5-data/dermamnist_28.npz"),
        here / "dermamnist_28.npz",
        here.parent / "assignment5-data/dermamnist_28.npz",
        here.parent / "BME1322-Assignment-5-2026F/assignment5-data/dermamnist_28.npz",
        Path("dermamnist_28.npz"),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    searched = "\n  ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not locate dermamnist_28.npz. Searched:\n  {searched}\n"
        "Pass --data /path/to/dermamnist_28.npz explicitly."
    )


def resolve_baseline_scores_path(path: Optional[str] = None) -> Optional[Path]:
    """Resolve baseline_scores.json if present."""
    if path:
        p = Path(path)
        return p.resolve() if p.is_file() else None
    here = Path(__file__).resolve().parent
    candidates = [
        Path("assignment5-data/baseline_scores.json"),
        Path("BME1322-Assignment-5-2026F/assignment5-data/baseline_scores.json"),
        here.parent / "assignment5-data/baseline_scores.json",
        here.parent / "BME1322-Assignment-5-2026F/assignment5-data/baseline_scores.json",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch seeds with deterministic cuDNN."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_arrays(path: Optional[str] = None) -> Dict[str, np.ndarray]:
    """Load official train/val/test splits from dermamnist_28.npz."""
    npz_path = resolve_data_path(path)
    data = np.load(npz_path)
    out: Dict[str, np.ndarray] = {}
    for split in ("train", "val", "test"):
        out[f"{split}_x"] = data[f"{split}_images"].astype(np.uint8)
        out[f"{split}_y"] = data[f"{split}_labels"].ravel().astype(np.int64)
    return out


def apply_spatial_mask(tensor: torch.Tensor, mask_mode: Optional[str]) -> torch.Tensor:
    """Apply input mask probe (handout §4.8.3) to a (C, 28, 28) tensor.

    - border_only: keep outer 4-pixel border, zero out center 20x20 ([4:24, 4:24]).
    - center_only: keep center 20x20, zero out outer 4-pixel border.
    """
    if mask_mode is None or mask_mode == "none":
        return tensor
    masked = tensor.clone()
    if mask_mode == "border_only":
        masked[:, 4:24, 4:24] = 0.0
    elif mask_mode == "center_only":
        masked[:, :4, :] = 0.0
        masked[:, 24:, :] = 0.0
        masked[:, :, :4] = 0.0
        masked[:, :, 24:] = 0.0
    else:
        raise ValueError(f"Unknown mask_mode: {mask_mode}")
    return masked


class DermaDataset(Dataset):
    """DermaMNIST dataset with protocol-exact augmentations and normalization."""

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        train: bool = False,
        mean: Sequence[float] = MEAN,
        std: Sequence[float] = STD,
        mask_mode: Optional[str] = None,
    ) -> None:
        self.images = images
        self.labels = labels
        self.mask_mode = mask_mode

        if train:
            self.tf = transforms.Compose([
                transforms.RandomResizedCrop(28, scale=(0.7, 1.0), antialias=True),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(0.1, 0.1, 0.1, 0.02),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ])

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        x = self.tf(Image.fromarray(self.images[idx]))
        if self.mask_mode is not None:
            x = apply_spatial_mask(x, self.mask_mode)
        return x, int(self.labels[idx])


def get_nested_subset_indices(n_total: int, fraction: float, seed: int = 0) -> np.ndarray:
    """Return deterministic nested subset indices (10% ⊂ 25% ⊂ 50% ⊂ 100%)."""
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_total)
    k = max(1, int(round(n_total * fraction)))
    return np.sort(perm[:k])


def make_loaders(
    arrays: Dict[str, np.ndarray],
    batch_size: int = 128,
    eval_batch_size: int = 256,
    num_workers: int = 4,
    pin_memory: bool = True,
    mean: Sequence[float] = MEAN,
    std: Sequence[float] = STD,
    mask_mode: Optional[str] = None,
    subset_indices: Optional[np.ndarray] = None,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, val, and test DataLoaders matching the handout §2.3 protocol."""
    train_x, train_y = arrays["train_x"], arrays["train_y"]
    if subset_indices is not None:
        train_x = train_x[subset_indices]
        train_y = train_y[subset_indices]

    effective_batch = min(batch_size, len(train_y))
    drop_last = len(train_y) >= batch_size

    train_ds = DermaDataset(train_x, train_y, train=True, mean=mean, std=std, mask_mode=mask_mode)
    val_ds = DermaDataset(arrays["val_x"], arrays["val_y"], train=False, mean=mean, std=std, mask_mode=mask_mode)
    test_ds = DermaDataset(arrays["test_x"], arrays["test_y"], train=False, mean=mean, std=std, mask_mode=mask_mode)

    use_pin = pin_memory and torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=effective_batch,
        shuffle=True,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=use_pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin,
    )
    return train_loader, val_loader, test_loader


def make_eval_loader(
    images: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 256,
    num_workers: int = 0,
    mean: Sequence[float] = MEAN,
    std: Sequence[float] = STD,
    mask_mode: Optional[str] = None,
) -> DataLoader:
    """Create a deterministic evaluation DataLoader."""
    ds = DermaDataset(images, labels, train=False, mean=mean, std=std, mask_mode=mask_mode)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
