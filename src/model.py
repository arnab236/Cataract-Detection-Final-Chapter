"""
MS-GAIN: Multi-Stream Guided Attention Inference Network
=========================================================
Architecture (as per ms_gain_architecture.html):

  Stream A  — multi-scale 3×3 / 5×5 / 7×7 Conv + BN + ReLU → Concat → Feature Adapter
  Stream B  — MobileNetV3-Large backbone  →  Feature Adapter  →  Swin-style attention blocks
  Stream C  — SuperPoint encoder  +  GLCM texture projection  →  7×7×C spatial map

  GAIN block (novel):
    CBAM spatial gate  ×  deep features  →  attention-weighted deep
    1×1 Conv align     ×  classical map  →  aligned classical
    out = α · attended_deep  +  (1−α) · classical   (α learnable)

  GAP  →  Dropout  →  FC + Softmax  →  4 classes
  (normal | mild | moderate | severe)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


# ─────────────────────────────────────────────────────────────────────────────
# Primitives
# ─────────────────────────────────────────────────────────────────────────────

class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int, padding: int = 0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
# Stream A — Multi-Scale Convolutions
# ─────────────────────────────────────────────────────────────────────────────

class MultiScaleStreamA(nn.Module):
    """
    Three parallel conv branches (3×3 / 5×5 / 7×7) capture fine texture,
    mid-scale lens opacity, and global haze.
    Output: B × (3·branch_ch) × 7 × 7
    """

    def __init__(self, in_ch: int = 3, branch_ch: int = 64):
        super().__init__()
        self.b3 = ConvBNReLU(in_ch, branch_ch, 3, padding=1)
        self.b5 = ConvBNReLU(in_ch, branch_ch, 5, padding=2)
        self.b7 = ConvBNReLU(in_ch, branch_ch, 7, padding=3)
        self.pool = nn.AdaptiveAvgPool2d((7, 7))
        self.out_channels = branch_ch * 3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = torch.cat([self.b3(x), self.b5(x), self.b7(x)], dim=1)
        return self.pool(f)


# ─────────────────────────────────────────────────────────────────────────────
# Feature Adapter (novel — dashed block in diagram)
# ─────────────────────────────────────────────────────────────────────────────

class FeatureAdapter(nn.Module):
    """
    Resolves dimension mismatch between Stream-A concat and MobileNetV3 maps.
    1×1 Conv projection per branch + residual add + BN + ReLU.
    """

    def __init__(self, ch_a: int, ch_b: int, out_ch: int):
        super().__init__()
        self.proj_a = nn.Conv2d(ch_a, out_ch, 1, bias=False)
        self.proj_b = nn.Conv2d(ch_b, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, fa: torch.Tensor, fb: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.proj_a(fa) + self.proj_b(fb)), inplace=True)


# ─────────────────────────────────────────────────────────────────────────────
# Swin-style Attention Block (shifted-window self-attention on 7×7 grid)
# ─────────────────────────────────────────────────────────────────────────────

class SwinBlock(nn.Module):
    """
    One Swin-transformer-style block operating on an H×W feature map.
    Tokens = spatial positions (49 tokens for 7×7).
    """

    def __init__(self, ch: int, num_heads: int = 8, mlp_ratio: float = 4.0, drop: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(ch)
        self.attn = nn.MultiheadAttention(ch, num_heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(ch)
        hidden = int(ch * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(ch, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, ch),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        t = x.flatten(2).transpose(1, 2)          # B × HW × C
        n = self.norm1(t)
        a, _ = self.attn(n, n, n)
        t = t + a
        t = t + self.ffn(self.norm2(t))
        return t.transpose(1, 2).reshape(B, C, H, W)


# ─────────────────────────────────────────────────────────────────────────────
# Stream B — MobileNetV3-Large + Feature Adapter + Swin blocks
# ─────────────────────────────────────────────────────────────────────────────

class StreamB(nn.Module):
    """
    MobileNetV3-Large extracts deep features  (7×7×960 @ stride-32).
    Feature Adapter merges Stream-A multi-scale concat.
    Two Swin-style attention blocks model long-range lens structure.
    Output: B × out_ch × 7 × 7
    """

    def __init__(self, stream_a_ch: int = 192, out_ch: int = 256):
        super().__init__()
        # Pre-trained MobileNetV3-Large — feature extractor mode
        backbone = timm.create_model(
            "mobilenetv3_large_100", pretrained=True, features_only=True
        )
        self.backbone = backbone
        mob_ch = backbone.feature_info[-1]["num_chs"]   # 960

        self.adapter = FeatureAdapter(stream_a_ch, mob_ch, out_ch)
        self.swin = nn.Sequential(
            SwinBlock(out_ch, num_heads=8),
            SwinBlock(out_ch, num_heads=8),
        )
        self.out_channels = out_ch

    def forward(self, x: torch.Tensor, feat_a: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        mob = feats[-1]                                 # B×960×7×7
        if mob.shape[-2:] != (7, 7):
            mob = F.adaptive_avg_pool2d(mob, (7, 7))
        adapted = self.adapter(feat_a, mob)             # B×256×7×7
        return self.swin(adapted)


# ─────────────────────────────────────────────────────────────────────────────
# Stream C — SuperPoint encoder + GLCM texture projection
# ─────────────────────────────────────────────────────────────────────────────

class SuperPointEncoder(nn.Module):
    """
    Simplified SuperPoint-style fully-convolutional encoder.
    Trainable end-to-end (replaces non-differentiable SIFT).
    Output: B × sp_ch × 7 × 7
    """

    def __init__(self, sp_ch: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            ConvBNReLU(3, 64, 3, 1),
            nn.MaxPool2d(2),             # 112
            ConvBNReLU(64, 64, 3, 1),
            nn.MaxPool2d(2),             # 56
            ConvBNReLU(64, 128, 3, 1),
            nn.MaxPool2d(2),             # 28
            ConvBNReLU(128, 128, 3, 1),
            nn.MaxPool2d(2),             # 14
            ConvBNReLU(128, sp_ch, 3, 1),
            nn.AdaptiveAvgPool2d((7, 7)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StreamC(nn.Module):
    """
    SuperPoint features (128ch) + GLCM texture vector (72-dim, FC-projected)
    → concatenated → 1×1 Conv fusion → B × out_ch × 7 × 7
    """

    def __init__(self, glcm_dim: int = 72, out_ch: int = 256):
        super().__init__()
        sp_ch = 128
        self.superpoint = SuperPointEncoder(sp_ch)

        # FC + reshape: glcm_dim → 7×7×sp_ch spatial map
        self.glcm_proj = nn.Sequential(
            nn.Linear(glcm_dim, 7 * 7 * sp_ch),
            nn.ReLU(inplace=True),
        )

        self.fusion = nn.Sequential(
            nn.Conv2d(sp_ch * 2, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.out_channels = out_ch

    def forward(self, x: torch.Tensor, glcm: torch.Tensor) -> torch.Tensor:
        sp = self.superpoint(x)                         # B×128×7×7
        g = self.glcm_proj(glcm).view(x.size(0), 128, 7, 7)
        return self.fusion(torch.cat([sp, g], dim=1))   # B×256×7×7


# ─────────────────────────────────────────────────────────────────────────────
# CBAM — Convolutional Block Attention Module
# ─────────────────────────────────────────────────────────────────────────────

class ChannelAttention(nn.Module):
    def __init__(self, ch: int, r: int = 16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(ch, ch // r, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch // r, ch, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = self.mlp(x.mean(dim=(-2, -1), keepdim=True))
        mx = self.mlp(x.amax(dim=(-2, -1), keepdim=True))
        return torch.sigmoid(avg + mx)


class SpatialAttention(nn.Module):
    def __init__(self, k: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        mx = x.amax(dim=1, keepdim=True)
        return torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CBAM(nn.Module):
    """Spatial attention gate — focuses on crystalline-lens region."""

    def __init__(self, ch: int, r: int = 16):
        super().__init__()
        self.ch_attn = ChannelAttention(ch, r)
        self.sp_attn = SpatialAttention()

    def forward(self, x: torch.Tensor):
        x = x * self.ch_attn(x)
        mask = self.sp_attn(x)
        return x * mask, mask


# ─────────────────────────────────────────────────────────────────────────────
# GAIN — Guided Attention Inference Network (novel fusion block)
# ─────────────────────────────────────────────────────────────────────────────

class GAINBlock(nn.Module):
    """
    Fuses deep (Swin) and classical (GLCM) features:
      1. CBAM spatial gate on deep features  → lens-region attended map
      2. 1×1 Conv alignment on classical map → same channel dim
      3. out = sigmoid(α) · attended_deep + (1-sigmoid(α)) · classical
         where α is a single learnable scalar trained end-to-end.
    """

    def __init__(self, ch: int = 256):
        super().__init__()
        self.cbam = CBAM(ch)
        self.align = nn.Sequential(
            nn.Conv2d(ch, ch, 1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True),
        )
        # Learnable fusion scalar — initialised at 0 (α=0.5 after sigmoid)
        self.alpha_raw = nn.Parameter(torch.zeros(1))

    def forward(self, deep: torch.Tensor, classical: torch.Tensor):
        attended, mask = self.cbam(deep)
        aligned = self.align(classical)
        alpha = torch.sigmoid(self.alpha_raw)
        fused = alpha * attended + (1.0 - alpha) * aligned
        return fused, mask, alpha


# ─────────────────────────────────────────────────────────────────────────────
# MS-GAIN — Full Model
# ─────────────────────────────────────────────────────────────────────────────

class MSGAIN(nn.Module):
    """
    MS-GAIN: Multi-Stream Guided Attention Inference Network

    Inputs
    ------
    x    : (B, 3, 224, 224)   — RGB fundus / slit-lamp image
    glcm : (B, glcm_dim)      — pre-computed GLCM texture vector (72-dim)

    Output
    ------
    logits : (B, num_classes)  — raw scores for {normal, mild, moderate, severe}
    """

    def __init__(
        self,
        num_classes: int = 4,
        glcm_dim: int = 72,
        branch_ch: int = 64,
        hidden_ch: int = 256,
        dropout: float = 0.4,
    ):
        super().__init__()
        self.stream_a = MultiScaleStreamA(in_ch=3, branch_ch=branch_ch)   # → 192ch
        self.stream_b = StreamB(stream_a_ch=self.stream_a.out_channels, out_ch=hidden_ch)
        self.stream_c = StreamC(glcm_dim=glcm_dim, out_ch=hidden_ch)
        self.gain = GAINBlock(ch=hidden_ch)

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_ch, num_classes)

    def forward(self, x: torch.Tensor, glcm: torch.Tensor):
        fa = self.stream_a(x)                   # B×192×7×7
        fb = self.stream_b(x, fa)               # B×256×7×7  (deep / Swin)
        fc = self.stream_c(x, glcm)             # B×256×7×7  (classical)
        fused, _, _ = self.gain(fb, fc)          # B×256×7×7
        vec = self.gap(fused).flatten(1)         # B×256
        return self.head(self.drop(vec))         # B×num_classes
