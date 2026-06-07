"""PyTorch Dataset for the cataract classification task.

Each sample returns a triple ``(image_tensor, classical_tensor, label)`` where:
  * ``image_tensor``     — augmented/normalized image, shape (3, H, W).
  * ``classical_tensor`` — precomputed SIFT+GLCM feature vector, shape (D,).
  * ``label``            — int class index (0=normal, 1=cataract per config).

Classical features are extracted on CPU (numpy) from the *raw* image (resized,
no normalization) and cached to disk so they are computed only once per image.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..models.classical_cv import ClassicalCVExtractor

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _list_images(split_dir: str, class_names: List[str]) -> List[Tuple[str, int]]:
    """Scan ``split_dir/<class>/*`` and return (path, label) pairs."""
    samples: List[Tuple[str, int]] = []
    for label, cls in enumerate(class_names):
        cls_dir = os.path.join(split_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
        for fname in sorted(os.listdir(cls_dir)):
            ext = os.path.splitext(fname)[1].lower()
            if ext in _IMG_EXTS:
                samples.append((os.path.join(cls_dir, fname), label))
    return samples


class CataractDataset(Dataset):
    """Dataset reading a single split directory (train/val/test)."""

    def __init__(
        self,
        split_dir: str,
        cfg: Dict[str, Any],
        transform: A.Compose,
        vlad_codebook: Optional[np.ndarray] = None,
    ):
        self.cfg = cfg
        self.split_dir = split_dir
        self.transform = transform
        self.class_names = list(cfg["data"]["class_names"])
        self.image_size = int(cfg["data"]["image_size"])

        self.samples = _list_images(split_dir, self.class_names)
        if not self.samples:
            raise RuntimeError(
                f"No images found under '{split_dir}'. Expected subfolders: "
                f"{self.class_names}. Did you run the data split?"
            )

        self.extractor = ClassicalCVExtractor(cfg, vlad_codebook=vlad_codebook)
        self.feature_dim = self.extractor.feature_dim

        # Classical-feature disk cache.
        self.cache_enabled = bool(cfg["data"].get("cache_classical", True))
        self.cache_dir = cfg["data"].get("cache_dir", "outputs/.classical_cache")
        if self.cache_enabled:
            os.makedirs(self.cache_dir, exist_ok=True)
        # Cache key salt: invalidates cached vectors when the classical-CV config
        # (or image size, which affects extraction) changes.
        salt = {
            "classical_cv": cfg["classical_cv"],
            "image_size": self.image_size,
            "uses_codebook": vlad_codebook is not None,
        }
        self._cfg_hash = hashlib.md5(
            repr(sorted(salt["classical_cv"].items())).encode("utf-8")
            + repr((salt["image_size"], salt["uses_codebook"])).encode("utf-8")
        ).hexdigest()[:10]

    def __len__(self) -> int:
        return len(self.samples)

    # ---- classical feature handling (with caching) --------------------
    def _cache_path(self, img_path: str) -> str:
        key = hashlib.md5(os.path.abspath(img_path).encode("utf-8")).hexdigest()
        return os.path.join(self.cache_dir, f"{key}_{self._cfg_hash}.npy")

    def _get_classical(self, img_path: str, rgb_resized: np.ndarray) -> np.ndarray:
        if self.cache_enabled:
            cpath = self._cache_path(img_path)
            if os.path.exists(cpath):
                return np.load(cpath)
            vec = self.extractor.extract(rgb_resized)
            np.save(cpath, vec)
            return vec
        return self.extractor.extract(rgb_resized)

    # ---- item ----------------------------------------------------------
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        img_path, label = self.samples[idx]

        bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        # Raw (resized, un-normalized) image for classical feature extraction.
        rgb_resized = cv2.resize(rgb, (self.image_size, self.image_size))
        classical_vec = self._get_classical(img_path, rgb_resized).astype(np.float32)

        # Deep-stream image (augmented + normalized) via albumentations.
        augmented = self.transform(image=rgb)
        image_tensor = augmented["image"].float()

        classical_tensor = torch.from_numpy(classical_vec)
        return image_tensor, classical_tensor, int(label)

    # ---- helpers -------------------------------------------------------
    def labels(self) -> List[int]:
        return [lbl for _, lbl in self.samples]

    def class_distribution(self) -> Dict[str, int]:
        dist = {c: 0 for c in self.class_names}
        for _, lbl in self.samples:
            dist[self.class_names[lbl]] += 1
        return dist
