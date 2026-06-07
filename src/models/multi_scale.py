"""Stream 1 — Parallel multi-scale feature extraction.

Three parallel convolutional branches (3x3, 5x5, 7x7), each followed by
BatchNorm + ReLU, process the input image at different receptive fields. Their
outputs are concatenated along the channel dimension and then projected back to
``project_to_rgb`` channels (default 3) via a 1x1 convolution so the result can
be consumed by ImageNet-pretrained backbones that expect 3-channel input.
"""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn


class _ConvBranch(nn.Module):
    """Single conv branch: Conv(k) -> BN -> ReLU, padding preserves H,W."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int):
        super().__init__()
        padding = kernel_size // 2  # 'same' spatial size
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MultiScaleFeatureExtractor(nn.Module):
    """Parallel 3x3 / 5x5 / 7x7 branches -> concat -> 1x1 projection.

    Input : (B, in_channels, H, W)
    Output: (B, project_to_rgb, H, W)
    """

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        in_ch = int(cfg["data"]["channels"])
        ms = cfg["model"]["multi_scale"]
        out_per_branch = int(ms["out_channels_per_branch"])
        project_to = int(ms["project_to_rgb"])

        self.branch3 = _ConvBranch(in_ch, out_per_branch, kernel_size=3)
        self.branch5 = _ConvBranch(in_ch, out_per_branch, kernel_size=5)
        self.branch7 = _ConvBranch(in_ch, out_per_branch, kernel_size=7)

        concat_ch = out_per_branch * 3
        # 1x1 conv projects the concatenated multi-scale features back to the
        # channel count expected by the pretrained backbones.
        self.project = nn.Sequential(
            nn.Conv2d(concat_ch, project_to, kernel_size=1, bias=False),
            nn.BatchNorm2d(project_to),
            nn.ReLU(inplace=True),
        )
        self.out_channels = project_to

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b3 = self.branch3(x)
        b5 = self.branch5(x)
        b7 = self.branch7(x)
        concat = torch.cat([b3, b5, b7], dim=1)
        return self.project(concat)
