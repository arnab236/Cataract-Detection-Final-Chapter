"""
Central configuration for the Cataract Detection project.

Everything tunable lives here so the rest of the code stays clean.
Edit the values below (or override them from the command line in train.py).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
BINARY_DATA_DIR = DATA_DIR / "binary"        # cataract vs. normal
SEVERITY_DATA_DIR = DATA_DIR / "severity"    # mild / moderate / severe

OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = OUTPUT_DIR / "models"
RESULTS_DIR = OUTPUT_DIR / "results"
FIGURE_DIR = OUTPUT_DIR / "figures"
LOG_DIR = OUTPUT_DIR / "logs"

for _d in (MODEL_DIR, RESULTS_DIR, FIGURE_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Class definitions
# --------------------------------------------------------------------------- #
BINARY_CLASSES = ["normal", "cataract"]      # index 0 = normal, 1 = cataract (positive)
POSITIVE_INDEX = 1                            # "cataract" is the positive class

SEVERITY_CLASSES = ["mild", "moderate", "severe"]


@dataclass
class Config:
    # ---- image / input ---------------------------------------------------- #
    image_size: int = 224
    in_channels: int = 3

    # ---- multi-scale feature extractor ------------------------------------ #
    ms_out_channels: int = 32          # channels produced by EACH conv branch
    ms_kernels: tuple = (3, 5, 7)      # parallel kernel sizes from the diagram

    # ---- classical CV stream (SIFT + GLCM) -------------------------------- #
    sift_n_features: int = 128         # length of the aggregated SIFT descriptor
    glcm_distances: tuple = (1, 2, 3)
    glcm_angles: tuple = (0.0, 0.7853981633974483, 1.5707963267948966, 2.356194490192345)
    # (0, 45, 90, 135 degrees in radians)
    classical_feature_dim: int = field(init=False)

    # ---- hybrid backbone -------------------------------------------------- #
    mobilenet_name: str = "mobilenetv3_large_100"
    swin_name: str = "swin_tiny_patch4_window7_224"
    pretrained_backbone: bool = True
    fusion_dim: int = 512              # width of the 1x1 conv fusion layer

    # ---- training --------------------------------------------------------- #
    batch_size: int = 16
    num_epochs: int = 30
    lr: float = 3e-4
    weight_decay: float = 1e-4
    num_workers: int = 0               # set >0 on Linux; keep 0 on Windows to avoid issues
    seed: int = 42

    # ---- loss / false-negative control ------------------------------------ #
    # We care a LOT about not missing cataract (false negatives), so the
    # positive class is up-weighted and we use focal loss.
    use_focal_loss: bool = True
    focal_gamma: float = 2.0
    positive_class_weight: float = 2.0     # > 1.0 penalises missed cataracts harder
    # Decision threshold is tuned on the validation set to hit a recall target.
    target_recall: float = 0.97            # minimum recall (sensitivity) we want

    # ---- misc ------------------------------------------------------------- #
    device: str = "cuda" if os.environ.get("FORCE_CPU") != "1" else "cpu"

    def __post_init__(self):
        # GLCM produces 6 Haralick properties, per distance, per angle, per channel(gray=1)
        glcm_props = 6
        glcm_dim = glcm_props * len(self.glcm_distances) * len(self.glcm_angles)
        self.classical_feature_dim = self.sift_n_features + glcm_dim


# A ready-to-use default instance
cfg = Config()
