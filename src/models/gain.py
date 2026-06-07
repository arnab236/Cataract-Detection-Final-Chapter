"""GAIN — Guided Attention Inference Network fusion stage.

The GAIN module fuses the hybrid-backbone feature map with the projected
classical-CV feature map and learns a spatial attention map that focuses on the
lens region.

Pipeline:
  backbone_feat (B, Cb, H, W)  ┐
                               ├─ concat ─> 1x1 Conv Fusion ─> fused (B, Cf, H, W)
  classical_feat (B, Cp, H, W) ┘                                   │
                                                                   ├─ attention head (1x1 -> sigmoid) -> A (B, 1, H, W)
                                                                   │
                          attended = fused * A  ──> Global Average Pooling ──> (B, Cf)

The 1x1 convolutional fusion layer (``self.fusion``) is the canonical target
for Grad-CAM, since it is where backbone and classical evidence are combined and
where lens-region attention is computed.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn


class GAIN(nn.Module):
    """1x1 conv fusion + guided spatial attention + global average pooling."""

    def __init__(self, cfg: Dict[str, Any], backbone_channels: int, classical_channels: int):
        super().__init__()
        gcfg = cfg["model"]["gain"]
        fusion_channels = int(gcfg["fusion_channels"])

        in_ch = backbone_channels + classical_channels
        # 1x1 convolutional fusion layer (Grad-CAM target).
        self.fusion = nn.Sequential(
            nn.Conv2d(in_ch, fusion_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(fusion_channels),
            nn.ReLU(inplace=True),
        )

        # Attention head: produces a single-channel spatial map in [0, 1]
        # highlighting the lens region.
        self.attention = nn.Sequential(
            nn.Conv2d(fusion_channels, fusion_channels // 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(fusion_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(fusion_channels // 2, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.out_features = fusion_channels

        # Exposed for Grad-CAM hooks / visualization.
        self.last_fused: torch.Tensor | None = None
        self.last_attention: torch.Tensor | None = None

    def forward(
        self, backbone_feat: torch.Tensor, classical_feat: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (pooled_vector (B, Cf), attention_map (B, 1, H, W))."""
        x = torch.cat([backbone_feat, classical_feat], dim=1)
        fused = self.fusion(x)

        attn = self.attention(fused)
        attended = fused * attn  # broadcast over channels

        # Cache for visualization / Grad-CAM.
        self.last_fused = fused
        self.last_attention = attn

        pooled = self.gap(attended).flatten(1)  # (B, Cf)
        return pooled, attn
