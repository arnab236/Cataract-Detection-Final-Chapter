"""Full model assembly — wires together every stream and stage:

    image ─> MultiScaleFeatureExtractor ─> HybridBackbone ┐
                                                          ├─> GAIN ─> Head ─> logits
    classical_vec ─> ClassicalProjector ──────────────────┘

The classical (SIFT+GLCM) vector is precomputed on CPU in the Dataset and
passed into ``forward`` alongside the image tensor.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from .backbone import HybridBackbone
from .classical_cv import ClassicalProjector
from .gain import GAIN
from .multi_scale import MultiScaleFeatureExtractor


class CataractClassifier(nn.Module):
    """End-to-end Cataract vs Normal classifier.

    Args:
        cfg: parsed configuration dict.
        classical_feature_dim: length of the precomputed classical vector
            (must match ``ClassicalCVExtractor.feature_dim``).
    """

    def __init__(self, cfg: Dict[str, Any], classical_feature_dim: int):
        super().__init__()
        self.cfg = cfg

        # Stream 1 — multi-scale parallel convs.
        self.multi_scale = MultiScaleFeatureExtractor(cfg)

        # Backbone — MobileNetV3 + Swin hybrid.
        self.backbone = HybridBackbone(cfg)

        # Classical stream projector (vector -> spatial map at backbone size).
        classical_channels = int(cfg["model"]["gain"]["classical_proj_channels"])
        self.classical_projector = ClassicalProjector(
            feature_dim=classical_feature_dim,
            out_channels=classical_channels,
            spatial_size=self.backbone.spatial_size,
            dropout=float(cfg["model"]["head"]["dropout"]),
        )

        # GAIN fusion + attention.
        self.gain = GAIN(
            cfg,
            backbone_channels=self.backbone.out_channels,
            classical_channels=classical_channels,
        )

        # Classification head.
        num_classes = int(cfg["model"]["head"]["num_classes"])
        dropout = float(cfg["model"]["head"]["dropout"])
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.gain.out_features, num_classes),
        )

    def forward(
        self,
        image: torch.Tensor,
        classical_vec: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            image: (B, 3, H, W) normalized image tensor.
            classical_vec: (B, feature_dim) precomputed classical features.
            return_attention: if True, also return the GAIN attention map.

        Returns:
            logits (B, num_classes), optionally with attention (B, 1, h, w).
        """
        ms = self.multi_scale(image)              # (B, 3, H, W)
        feat = self.backbone(ms)                  # (B, Cb, h, w)
        classical_map = self.classical_projector(classical_vec)  # (B, Cp, h, w)

        pooled, attn = self.gain(feat, classical_map)  # (B, Cf), (B,1,h,w)
        logits = self.head(pooled)                # (B, num_classes)

        if return_attention:
            return logits, attn
        return logits


def build_model(
    cfg: Dict[str, Any],
    classical_feature_dim: int,
    device: Optional[torch.device] = None,
) -> CataractClassifier:
    """Factory: build the model and move it to ``device``."""
    model = CataractClassifier(cfg, classical_feature_dim)
    if device is not None:
        model = model.to(device)
    return model
