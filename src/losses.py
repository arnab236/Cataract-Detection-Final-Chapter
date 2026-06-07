"""
Loss functions designed to minimise false negatives for cataract detection.

CombinedLoss = FocalLoss (class-weighted + label-smoothed)
             + SensitivityRegulariser (penalises missed cataract samples)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal loss with optional per-class weights and label smoothing.
    gamma > 0 down-weights easy examples and focuses on hard ones.
    """

    def __init__(
        self,
        weight: torch.Tensor | None = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.1,
    ):
        super().__init__()
        self.register_buffer("weight", weight)   # None → uniform
        self.gamma = gamma
        self.eps = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        C = logits.size(1)
        log_p = F.log_softmax(logits, dim=1)
        p = log_p.exp()

        # Smooth one-hot targets
        with torch.no_grad():
            smooth = torch.full_like(logits, self.eps / (C - 1))
            smooth.scatter_(1, targets.unsqueeze(1), 1.0 - self.eps)

        ce = -(smooth * log_p)                      # B×C

        if self.weight is not None:
            w = self.weight.to(logits.device)
            ce = ce * w.unsqueeze(0)

        ce = ce.sum(dim=1)                          # B

        # Focal weight by true-class probability
        p_t = p.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_w = (1.0 - p_t).pow(self.gamma)

        return (focal_w * ce).mean()


class SensitivityRegulariser(nn.Module):
    """
    Extra penalty for missing any cataract sample.
    For every sample whose true label is cataract (≥1), we maximise the total
    predicted probability for all cataract classes, which directly pushes
    recall / sensitivity up and false-negative rate down.
    """

    def __init__(self, lam: float = 0.35):
        super().__init__()
        self.lam = lam

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        cataract_mask = targets > 0
        if cataract_mask.sum() == 0:
            return logits.new_zeros(1).squeeze()

        probs = F.softmax(logits, dim=1)
        # P(any cataract) for each sample
        cataract_prob = probs[:, 1:].sum(dim=1)          # ignore class-0 (normal)
        fn_loss = -torch.log(cataract_prob[cataract_mask] + 1e-7).mean()
        return self.lam * fn_loss


class CombinedLoss(nn.Module):
    """
    Focal + SensitivityRegulariser.
    Returns (total, focal_item, sensitivity_item) for logging.
    """

    def __init__(
        self,
        class_weights: torch.Tensor | None = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.1,
        lam_fn: float = 0.35,
    ):
        super().__init__()
        self.focal = FocalLoss(weight=class_weights, gamma=gamma, label_smoothing=label_smoothing)
        self.sens  = SensitivityRegulariser(lam=lam_fn)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        fl = self.focal(logits, targets)
        sl = self.sens(logits, targets)
        return fl + sl, fl.item(), sl.item()
