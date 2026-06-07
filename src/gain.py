"""
GAIN -- Guided Attention Inference Network  +  1x1 Convolutional Fusion Layer.

Two jobs, matching the diagram:

1. **Guided attention** over the backbone's spatial feature map so the network
   learns to focus on the LENS region.  We produce a single-channel attention
   mask (sigmoid) and use it to attention-pool the spatial features.  The mask is
   returned so the training loop can apply GAIN's "attention-mining" loss
   (masking out the attended region should *reduce* the cataract score, which
   forces attention onto genuinely discriminative lens pixels).

2. **1x1 convolutional fusion** that fuses three streams into one vector:
       - attention-pooled spatial features (local, lens-focused)
       - hybrid global vector (MobileNetV3 + Swin)
       - classical CV features (SIFT + GLCM), passed through a small encoder
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GAINFusion(nn.Module):
    def __init__(
        self,
        spatial_channels: int,
        global_dim: int,
        classical_dim: int,
        fusion_dim: int = 512,
    ):
        super().__init__()

        # --- attention head over the spatial map (focus on lens region) ----- #
        self.attention = nn.Sequential(
            nn.Conv2d(spatial_channels, spatial_channels // 2, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(spatial_channels // 2, 1, kernel_size=1),
        )

        # --- encoder for the classical CV feature vector -------------------- #
        self.classical_encoder = nn.Sequential(
            nn.Linear(classical_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
        )

        # --- 1x1 convolutional fusion layer --------------------------------- #
        fused_in = spatial_channels + global_dim + 128
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(fused_in, fusion_dim, kernel_size=1),
            nn.BatchNorm2d(fusion_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, spatial_map, global_vec, classical_vec):
        """
        spatial_map:  (B, C, h, w)
        global_vec:   (B, global_dim)
        classical_vec:(B, classical_dim)

        Returns:
            fused_vec:     (B, fusion_dim)   -- goes to GAP + FC head
            attention_map: (B, 1, h, w)      -- for visualisation / GAIN loss
        """
        # 1) spatial attention mask
        att_logits = self.attention(spatial_map)             # (B, 1, h, w)
        att_map = torch.sigmoid(att_logits)                  # focus weights in [0,1]

        # 2) attention-pool the spatial features (weighted GAP)
        weighted = spatial_map * att_map                     # broadcast over channels
        denom = att_map.sum(dim=(2, 3), keepdim=True) + 1e-6
        att_pooled = weighted.sum(dim=(2, 3), keepdim=True) / denom   # (B, C, 1, 1)

        # 3) encode classical CV features
        classical_enc = self.classical_encoder(classical_vec)        # (B, 128)

        # 4) build a (B, fused_in, 1, 1) tensor and apply the 1x1 conv fusion
        global_4d = global_vec.unsqueeze(-1).unsqueeze(-1)           # (B, G, 1, 1)
        classical_4d = classical_enc.unsqueeze(-1).unsqueeze(-1)     # (B, 128, 1, 1)
        concat = torch.cat([att_pooled, global_4d, classical_4d], dim=1)

        fused = self.fusion_conv(concat)                            # (B, fusion_dim, 1, 1)
        fused_vec = fused.flatten(1)                                # (B, fusion_dim)
        return fused_vec, att_map

    @staticmethod
    def masked_spatial(spatial_map, att_map, threshold: float = 0.5):
        """
        Helper for GAIN attention-mining: soft-erase the attended region from the
        spatial map.  Returns a spatial map with the high-attention area removed.
        """
        # soft mask: 1 where attention is LOW (i.e. erase the high-attention area)
        erase = torch.sigmoid((threshold - att_map) * 10.0)
        return spatial_map * erase
