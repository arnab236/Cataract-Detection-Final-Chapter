"""Image preprocessing and augmentation pipelines built on albumentations.

Two pipelines are exposed:
  * ``build_train_transforms`` — flips, rotation, CLAHE (fundus enhancement),
    brightness/contrast jitter, normalization, tensor conversion.
  * ``build_eval_transforms`` — deterministic resize + (optional) CLAHE +
    normalization for validation / test / inference.

All transforms operate on RGB ``uint8`` numpy arrays (H, W, 3) and return a
``torch.FloatTensor`` of shape (3, H, W) under the ``"image"`` key.
"""

from __future__ import annotations

from typing import Any, Dict

import albumentations as A
from albumentations.pytorch import ToTensorV2


def build_train_transforms(cfg: Dict[str, Any]) -> A.Compose:
    """Training-time augmentation pipeline."""
    aug = cfg["augmentation"]
    size = cfg["data"]["image_size"]

    transforms = [A.Resize(size, size)]

    if aug.get("use_clahe", True):
        transforms.append(
            A.CLAHE(clip_limit=float(aug["clahe_clip_limit"]), p=0.5)
        )

    transforms.extend(
        [
            A.HorizontalFlip(p=float(aug["hflip_prob"])),
            A.VerticalFlip(p=float(aug["vflip_prob"])),
            A.Rotate(limit=int(aug["rotation_limit"]), border_mode=0, p=0.5),
            A.RandomBrightnessContrast(p=float(aug["brightness_contrast_prob"])),
            A.Normalize(mean=aug["mean"], std=aug["std"]),
            ToTensorV2(),
        ]
    )
    return A.Compose(transforms)


def build_eval_transforms(cfg: Dict[str, Any]) -> A.Compose:
    """Deterministic pipeline for val/test/inference (no random augmentation)."""
    aug = cfg["augmentation"]
    size = cfg["data"]["image_size"]

    transforms = [A.Resize(size, size)]
    if aug.get("use_clahe", True):
        # Applied deterministically (p=1.0) for consistent enhancement.
        transforms.append(A.CLAHE(clip_limit=float(aug["clahe_clip_limit"]), p=1.0))
    transforms.extend(
        [
            A.Normalize(mean=aug["mean"], std=aug["std"]),
            ToTensorV2(),
        ]
    )
    return A.Compose(transforms)
