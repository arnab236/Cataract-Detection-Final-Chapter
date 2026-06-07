"""
Loss functions tuned to MINIMISE FALSE NEGATIVES (missed cataracts).

- Weighted Focal Loss: focal loss focuses learning on hard examples; the
  per-class weight lets us penalise missing the positive (cataract) class harder.
- The GAIN attention-mining loss is added in train.py.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Multi-class focal loss with optional per-class alpha weights.

    alpha: tensor of shape (num_classes,) or None
    gamma: focusing parameter (0 == standard weighted CE)
    """

    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("alpha", alpha if alpha is not None else None)

    def forward(self, logits, targets):
        logp = F.log_softmax(logits, dim=1)
        p = logp.exp()
        # gather the prob of the true class
        logp_t = logp.gather(1, targets.unsqueeze(1)).squeeze(1)
        p_t = p.gather(1, targets.unsqueeze(1)).squeeze(1)

        focal = (1.0 - p_t) ** self.gamma * (-logp_t)

        if self.alpha is not None:
            a_t = self.alpha.gather(0, targets)
            focal = a_t * focal

        return focal.mean()


def build_classification_loss(cfg, num_classes: int, class_weights=None):
    """
    Returns a loss module. For the binary cataract head we up-weight the positive
    (cataract) class so the model is reluctant to miss it.
    """
    if class_weights is not None:
        alpha = torch.tensor(class_weights, dtype=torch.float32)
    elif num_classes == 2:
        # index 1 (cataract) up-weighted
        alpha = torch.tensor([1.0, cfg.positive_class_weight], dtype=torch.float32)
    else:
        alpha = torch.ones(num_classes, dtype=torch.float32)

    if cfg.use_focal_loss:
        return FocalLoss(alpha=alpha, gamma=cfg.focal_gamma)
    return nn.CrossEntropyLoss(weight=alpha)
