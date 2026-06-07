"""
Hybrid backbone:  MobileNetV3  +  Swin Transformer  (from `timm`).

MobileNetV3 captures efficient local CNN features; the Swin Transformer captures
global self-attention context.  We extract a pooled feature vector from each and
concatenate them into a single representation that is later fused with the
classical-CV features inside the GAIN module.

The backbone also returns a spatial feature map (from MobileNetV3) so that the
GAIN attention module can produce a spatial attention mask over the lens region.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import timm


class HybridBackbone(nn.Module):
    def __init__(self, mobilenet_name: str, swin_name: str, pretrained: bool = True):
        super().__init__()

        # --- MobileNetV3: keep spatial map (features_only) ------------------ #
        self.mobilenet = timm.create_model(
            mobilenet_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(4,),          # last stage feature map
        )
        self.mob_channels = self.mobilenet.feature_info.channels()[-1]

        # --- Swin Transformer: pooled global vector ------------------------- #
        self.swin = timm.create_model(
            swin_name,
            pretrained=pretrained,
            num_classes=0,             # remove classifier -> returns pooled features
        )
        self.swin_dim = self.swin.num_features

    @property
    def spatial_channels(self) -> int:
        return self.mob_channels

    @property
    def global_dim(self) -> int:
        return self.mob_channels + self.swin_dim

    def forward(self, x):
        """
        Returns:
            spatial_map: (B, C_mob, h, w)  -- for the GAIN attention mask
            global_vec:  (B, mob_dim + swin_dim) -- pooled hybrid global features
        """
        # MobileNetV3 spatial features
        mob_map = self.mobilenet(x)[-1]                      # (B, C, h, w)
        mob_vec = mob_map.mean(dim=(2, 3))                   # GAP -> (B, C)

        # Swin global features
        swin_vec = self.swin(x)                              # (B, swin_dim)

        global_vec = torch.cat([mob_vec, swin_vec], dim=1)   # (B, mob+swin)
        return mob_map, global_vec
