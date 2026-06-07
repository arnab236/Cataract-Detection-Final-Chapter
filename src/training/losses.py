"""Loss functions: standard cross-entropy and an optional focal loss for
class-imbalanced fundus datasets."""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Multi-class focal loss (Lin et al., 2017).

    FL = -alpha * (1 - p_t)^gamma * log(p_t)
    """

    def __init__(self, gamma: float = 2.0, alpha: float = 0.25, reduction: str = "mean"):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none")
        p_t = torch.exp(-ce)  # probability of the true class
        loss = self.alpha * (1.0 - p_t) ** self.gamma * ce
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def build_loss(cfg: Dict[str, Any]) -> nn.Module:
    """Construct the loss specified in the config."""
    tcfg = cfg["training"]
    name = str(tcfg.get("loss", "cross_entropy")).lower()
    if name == "focal":
        return FocalLoss(
            gamma=float(tcfg.get("focal_gamma", 2.0)),
            alpha=float(tcfg.get("focal_alpha", 0.25)),
        )
    # default: cross-entropy with optional label smoothing
    return nn.CrossEntropyLoss(label_smoothing=float(tcfg.get("label_smoothing", 0.0)))
