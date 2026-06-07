"""
Full Cataract Detection model -- wires the whole architecture together:

    Input (224x224x3)
        |
    Multi-Scale Feature Extraction (3x3 / 5x5 / 7x7 -> concat -> project)
        |
    MobileNetV3 + Swin Transformer Hybrid Backbone        Classical CV stream
        |                                                  (SIFT + GLCM vector)
        \------------------------\        /---------------------/
                          GAIN (1x1 Conv Fusion Layer, lens-focused attention)
                                          |
                            Global Average Pooling (built into fusion)
                                          |
                              Fully Connected (Softmax)
                                          |
                            Output: Cataract vs. Normal

The same backbone can be reused for the severity head (mild/moderate/severe).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.multiscale import MultiScaleFeatureExtractor
from src.backbone import HybridBackbone
from src.gain import GAINFusion


class CataractNet(nn.Module):
    def __init__(self, cfg, num_classes: int = 2):
        super().__init__()
        self.cfg = cfg

        self.multiscale = MultiScaleFeatureExtractor(
            in_channels=cfg.in_channels,
            branch_channels=cfg.ms_out_channels,
            kernels=cfg.ms_kernels,
        )

        self.backbone = HybridBackbone(
            mobilenet_name=cfg.mobilenet_name,
            swin_name=cfg.swin_name,
            pretrained=cfg.pretrained_backbone,
        )

        self.gain = GAINFusion(
            spatial_channels=self.backbone.spatial_channels,
            global_dim=self.backbone.global_dim,
            classical_dim=cfg.classical_feature_dim,
            fusion_dim=cfg.fusion_dim,
        )

        # main classifier head (Fully Connected -> Softmax)
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(cfg.fusion_dim, num_classes),
        )

        # auxiliary head used ONLY for the GAIN attention-mining loss
        self.spatial_classifier = nn.Sequential(
            nn.Linear(self.backbone.spatial_channels, num_classes),
        )

    def forward(self, image, classical_vec, mine_attention: bool = False):
        """
        image:         (B, 3, H, W)
        classical_vec: (B, classical_feature_dim)
        mine_attention: if True, also returns the GAIN attention-mining logits.

        Returns a dict with keys: logits, attention, (mining_logits).
        """
        ms = self.multiscale(image)                       # (B, 3, H, W)
        spatial_map, global_vec = self.backbone(ms)       # (B,C,h,w), (B,G)
        fused_vec, att_map = self.gain(spatial_map, global_vec, classical_vec)
        logits = self.classifier(fused_vec)

        out = {"logits": logits, "attention": att_map}

        if mine_attention:
            # Erase the attended (lens) region and classify what's left.
            erased = self.gain.masked_spatial(spatial_map, att_map)
            erased_pooled = erased.mean(dim=(2, 3))       # (B, C)
            out["mining_logits"] = self.spatial_classifier(erased_pooled)

        return out


def build_model(cfg, num_classes: int = 2) -> CataractNet:
    return CataractNet(cfg, num_classes=num_classes)
