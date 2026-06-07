"""Hybrid backbone — MobileNetV3 (local CNN features) + Swin Transformer
(global attention), merged into a single spatial feature map.

* MobileNetV3-Small (``torchvision``) provides lightweight local features.
* Swin-Tiny (``timm``) provides global self-attention features.

Both are run on the same 3-channel 224x224 input produced by the multi-scale
stream and emit a 7x7 spatial grid; their channel dimensions are merged via
concatenation (default) or element-wise addition (after a 1x1 channel-align
projection).
"""

from __future__ import annotations

import math
from typing import Any, Dict

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import MobileNet_V3_Small_Weights


def _to_nchw(feat: torch.Tensor) -> torch.Tensor:
    """Normalize a Swin feature tensor to (B, C, H, W).

    timm Swin ``forward_features`` may return (B, H, W, C) or (B, L, C)
    depending on version; handle both.
    """
    if feat.dim() == 4:
        # (B, H, W, C) -> (B, C, H, W)
        return feat.permute(0, 3, 1, 2).contiguous()
    if feat.dim() == 3:
        b, length, c = feat.shape
        side = int(round(math.sqrt(length)))
        assert side * side == length, f"Non-square token grid: {length}"
        return feat.transpose(1, 2).reshape(b, c, side, side).contiguous()
    raise ValueError(f"Unexpected Swin feature ndim: {feat.dim()}")


class HybridBackbone(nn.Module):
    """MobileNetV3 + Swin Transformer hybrid feature extractor.

    Input : (B, 3, 224, 224)
    Output: (B, out_channels, H, W)  with H == W == ``spatial_size``
    """

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        bcfg = cfg["model"]["backbone"]
        self.merge = str(bcfg["merge"]).lower()

        # ---- MobileNetV3-Small ----------------------------------------
        weights = (
            MobileNet_V3_Small_Weights.IMAGENET1K_V1
            if bcfg["mobilenet_pretrained"]
            else None
        )
        mobilenet = models.mobilenet_v3_small(weights=weights)
        # Keep only the convolutional feature extractor (drop classifier head).
        self.mobilenet_features = mobilenet.features
        mobilenet_out = 576  # channel count of mobilenet_v3_small.features

        # ---- Swin-Tiny -------------------------------------------------
        self.swin = timm.create_model(
            bcfg["swin_model"],
            pretrained=bool(bcfg["swin_pretrained"]),
            num_classes=0,
            global_pool="",
        )
        swin_out = int(self.swin.num_features)  # 768 for swin_tiny

        # ---- Merge strategy -------------------------------------------
        if self.merge == "concat":
            self.align_mobilenet = nn.Identity()
            self.align_swin = nn.Identity()
            self.out_channels = mobilenet_out + swin_out
        elif self.merge == "add":
            merge_dim = min(mobilenet_out, swin_out)
            self.align_mobilenet = nn.Conv2d(mobilenet_out, merge_dim, kernel_size=1)
            self.align_swin = nn.Conv2d(swin_out, merge_dim, kernel_size=1)
            self.out_channels = merge_dim
        else:
            raise ValueError(f"Unknown merge strategy: {self.merge}")

        # Both branches emit a 7x7 grid for 224x224 input.
        self.spatial_size = 7

        if bool(bcfg.get("freeze", False)):
            self.freeze()

    def freeze(self) -> None:
        """Freeze pretrained backbone weights (alignment convs stay trainable)."""
        for p in self.mobilenet_features.parameters():
            p.requires_grad = False
        for p in self.swin.parameters():
            p.requires_grad = False

    def unfreeze(self) -> None:
        for p in self.mobilenet_features.parameters():
            p.requires_grad = True
        for p in self.swin.parameters():
            p.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # MobileNet path -> (B, 576, 7, 7)
        m = self.mobilenet_features(x)

        # Swin path -> (B, C, H, W)
        s = self.swin.forward_features(x)
        s = _to_nchw(s)

        # Align spatial sizes defensively (handles any off-by-one across versions).
        if s.shape[-2:] != m.shape[-2:]:
            s = F.interpolate(s, size=m.shape[-2:], mode="bilinear", align_corners=False)

        m = self.align_mobilenet(m)
        s = self.align_swin(s)

        if self.merge == "concat":
            return torch.cat([m, s], dim=1)
        return m + s
