"""Model definitions for Assignment 5: SmallMLP, SmallCNN, SmallViT.

All models are trained from random initialization (no pretrained weights).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallMLP(nn.Module):
    """Part A: No-spatial-prior MLP baseline.

    Flatten(2352) -> Linear(hidden) -> BN -> ReLU -> Linear(hidden) -> BN -> ReLU -> Linear(7).
    hidden=256 gives ~0.671M params; hidden=512 gives ~1.47M params (widened control).
    """

    def __init__(self, num_classes: int = 7, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 28 * 28, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SmallCNN(nn.Module):
    """Part B: Small CNN trained from scratch (~0.647M params).

    Three stages (48 -> 96 -> 192), 28 -> 14 -> 7 spatial resolution so the
    final conv feature map is 7x7, aligning cell-by-cell with ViT's 7x7 tokens.
    """

    def __init__(
        self,
        num_classes: int = 7,
        widths: Tuple[int, int, int] = (48, 96, 192),
    ) -> None:
        super().__init__()
        w1, w2, w3 = widths

        def conv_block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
            )

        self.stem = conv_block(3, w1)
        self.stage1 = nn.Sequential(conv_block(w1, w1), nn.MaxPool2d(2))
        self.stage2 = nn.Sequential(conv_block(w1, w2), conv_block(w2, w2), nn.MaxPool2d(2))
        self.stage3 = nn.Sequential(conv_block(w2, w3), conv_block(w3, w3))
        self.head = nn.Linear(w3, num_classes)

    def get_target_layer(self) -> nn.Module:
        """Return the last 7x7 conv block for Grad-CAM hooking."""
        return self.stage3[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.head(x)


class TransformerBlock(nn.Module):
    """Pre-LN Transformer encoder block returning optional attention weights."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, Union[torch.Tensor, None]]:
        h = self.norm1(x)
        attn_out, weights = self.attn(
            h, h, h, need_weights=need_weights, average_attn_weights=False
        )
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, weights


class SmallViT(nn.Module):
    """Part C: Small ViT trained from scratch (~0.544M params).

    Patch 4x4 -> 7x7 = 49 tokens + 1 CLS token = 50 tokens.
    dim=128, depth=4, heads=4, mlp_ratio=2.0.
    """

    def __init__(
        self,
        num_classes: int = 7,
        img_size: int = 28,
        patch: int = 4,
        dim: int = 128,
        depth: int = 4,
        heads: int = 4,
        mlp_ratio: float = 2.0,
        freeze_pos_embed: bool = False,
    ) -> None:
        super().__init__()
        self.grid = img_size // patch
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.grid ** 2 + 1, dim))
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, heads, mlp_ratio=mlp_ratio) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

        if freeze_pos_embed:
            with torch.no_grad():
                self.pos_embed.zero_()
            self.pos_embed.requires_grad_(False)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B, 49, dim)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.pos_embed  # (B, 50, dim)

        attns: List[torch.Tensor] = []
        for blk in self.blocks:
            tokens, w = blk(tokens, need_weights=return_attention)
            if return_attention and w is not None:
                attns.append(w)  # (B, heads, 50, 50)

        logits = self.head(self.norm(tokens)[:, 0])
        if return_attention:
            return logits, attns
        return logits


def default_model_cfg(model_name: str, **overrides: Any) -> Dict[str, Any]:
    """Return canonical constructor kwargs for each model type."""
    if model_name == "mlp":
        cfg: Dict[str, Any] = {"num_classes": 7, "hidden": 256}
    elif model_name == "cnn":
        cfg = {"num_classes": 7, "widths": [48, 96, 192]}
    elif model_name == "vit":
        cfg = {
            "num_classes": 7,
            "img_size": 28,
            "patch": 4,
            "dim": 128,
            "depth": 4,
            "heads": 4,
            "mlp_ratio": 2.0,
            "freeze_pos_embed": False,
        }
    else:
        raise ValueError(f"Unknown model_name: {model_name}")
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def build_model(model_name: str, model_cfg: Dict[str, Any]) -> nn.Module:
    """Reconstruct a model solely from model_name and model_cfg."""
    cfg = dict(model_cfg)
    if model_name == "mlp":
        return SmallMLP(**cfg)
    if model_name == "cnn":
        if "widths" in cfg:
            cfg["widths"] = tuple(cfg["widths"])
        return SmallCNN(**cfg)
    if model_name == "vit":
        return SmallViT(**cfg)
    raise ValueError(f"Unknown model_name: {model_name}")


def count_parameters(model: nn.Module) -> int:
    """Return total number of parameters."""
    return sum(p.numel() for p in model.parameters())
