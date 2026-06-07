"""
Multi-Scale Feature Extraction (the "Parallel Stream" in the diagram).

Three parallel convolutional branches with kernels 3x3, 5x5 and 7x7, each
followed by BatchNorm + ReLU, are concatenated.  A 1x1 projection then maps the
concatenated features back to 3 channels so that the ImageNet-pretrained hybrid
backbone can consume them.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int):
        super().__init__()
        padding = kernel // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class MultiScaleFeatureExtractor(nn.Module):
    """
    Input:  (B, 3, H, W)
    Output: (B, 3, H, W)  -- multi-scale enriched, projected back to 3 channels
            so it can be fed into the pretrained backbone.
    Also exposes the rich concatenated map via `forward(..., return_concat=True)`.
    """

    def __init__(self, in_channels: int = 3, branch_channels: int = 32,
                 kernels=(3, 5, 7)):
        super().__init__()
        self.branches = nn.ModuleList(
            [ConvBNReLU(in_channels, branch_channels, k) for k in kernels]
        )
        concat_ch = branch_channels * len(kernels)
        # 1x1 projection back to 3 channels (keeps spatial size, lets us reuse
        # ImageNet-pretrained stems). A residual add preserves the raw image too.
        self.project = nn.Conv2d(concat_ch, in_channels, kernel_size=1)

    def forward(self, x, return_concat: bool = False):
        feats = [branch(x) for branch in self.branches]
        concat = torch.cat(feats, dim=1)          # (B, concat_ch, H, W)
        projected = self.project(concat)          # (B, 3, H, W)
        out = projected + x                        # residual: don't lose the original
        if return_concat:
            return out, concat
        return out
