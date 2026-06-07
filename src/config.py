"""
Central configuration for MS-GAIN Cataract Detection.
Edit values here to change hyperparameters, paths, and model settings.
"""
from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class Config:
    # ── Data ──────────────────────────────────────────────────────────────
    data_dir: str = "dataset"
    num_classes: int = 4
    class_names: Tuple[str, ...] = ("normal", "mild", "moderate", "severe")
    img_size: int = 224

    # ── Model ─────────────────────────────────────────────────────────────
    branch_channels: int = 64       # per branch in Stream A  → concat = 192
    hidden_channels: int = 256      # unified channel dim after adapters
    dropout: float = 0.4

    # ── Training ──────────────────────────────────────────────────────────
    batch_size: int = 16
    num_epochs: int = 60
    lr: float = 3e-4
    weight_decay: float = 1e-4
    patience: int = 12              # early-stopping patience (epochs)
    label_smoothing: float = 0.1
    focal_gamma: float = 2.0
    lambda_fn: float = 0.35         # sensitivity-regulariser weight

    # Class weights: cataract classes get higher weight → fewer false negatives
    # Order: normal, mild, moderate, severe
    class_weights: Tuple[float, ...] = (0.5, 1.5, 1.8, 2.0)

    # ── Scheduler ─────────────────────────────────────────────────────────
    warmup_epochs: int = 5
    min_lr: float = 1e-6

    # ── Paths ─────────────────────────────────────────────────────────────
    checkpoint_dir: str = "checkpoints"
    results_dir: str = "results"

    # ── Runtime ───────────────────────────────────────────────────────────
    device: str = "auto"        # "auto" | "cuda" | "cpu"
    num_workers: int = 0        # 0 is safest on Windows; increase if on Linux
    seed: int = 42
    mixed_precision: bool = True    # AMP (ignored if CPU)
