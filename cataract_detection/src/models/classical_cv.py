"""Classical computer-vision stream.

This module contains two distinct pieces:

1. :class:`ClassicalCVExtractor` — a **CPU / numpy** feature extractor that runs
   SIFT (keypoint descriptors aggregated via VLAD or mean pooling) and GLCM
   (Haralick texture properties) on a raw RGB image and returns a single,
   fixed-length feature vector.  This is used inside the ``Dataset`` so the
   (expensive) classical features are precomputed per sample and returned as a
   tensor alongside the image.

2. :class:`ClassicalProjector` — an ``nn.Module`` that projects the flat
   classical vector up to a spatial feature map ``(B, C, H, W)`` so it can be
   concatenated with the backbone feature map inside the GAIN fusion stage.

The extractor is deterministic given a fixed image; VLAD optionally uses a
pre-fit codebook (see :func:`fit_vlad_codebook`).
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
from skimage.feature import graycomatrix, graycoprops


# ===========================================================================
# CPU feature extractor (numpy)
# ===========================================================================
class ClassicalCVExtractor:
    """Extract a fixed-length SIFT + GLCM feature vector from an RGB image."""

    def __init__(self, cfg: Dict[str, Any], vlad_codebook: Optional[np.ndarray] = None):
        ccfg = cfg["classical_cv"]
        self.sift_nfeatures: int = int(ccfg["sift_nfeatures"])
        self.descriptor_dim: int = int(ccfg["sift_descriptor_dim"])
        self.aggregation: str = str(ccfg["sift_aggregation"]).lower()
        self.vlad_clusters: int = int(ccfg["vlad_clusters"])
        self.glcm_distances: List[int] = list(ccfg["glcm_distances"])
        self.glcm_angles_rad: List[float] = [math.radians(a) for a in ccfg["glcm_angles"]]
        self.glcm_levels: int = int(ccfg["glcm_levels"])
        self.glcm_props: List[str] = list(ccfg["glcm_props"])

        # OpenCV SIFT detector (contrib build provides cv2.SIFT_create).
        self._sift = cv2.SIFT_create(nfeatures=self.sift_nfeatures)

        # Optional pre-fit VLAD codebook of shape (k, descriptor_dim).
        self.vlad_codebook = vlad_codebook
        if self.aggregation == "vlad" and self.vlad_codebook is not None:
            assert self.vlad_codebook.shape == (
                self.vlad_clusters,
                self.descriptor_dim,
            ), "VLAD codebook shape mismatch with config."

    # ---- dimensions ----------------------------------------------------
    @property
    def sift_dim(self) -> int:
        if self.aggregation == "vlad":
            return self.vlad_clusters * self.descriptor_dim
        return self.descriptor_dim  # mean pooling

    @property
    def glcm_dim(self) -> int:
        # One averaged scalar per requested property -> "fixed 5-feature vector".
        return len(self.glcm_props)

    @property
    def feature_dim(self) -> int:
        return self.sift_dim + self.glcm_dim

    # ---- SIFT ----------------------------------------------------------
    def _sift_descriptors(self, gray: np.ndarray) -> np.ndarray:
        """Return (N, 128) float32 descriptors (possibly empty)."""
        _, desc = self._sift.detectAndCompute(gray, None)
        if desc is None or len(desc) == 0:
            return np.zeros((0, self.descriptor_dim), dtype=np.float32)
        return desc.astype(np.float32)

    def _aggregate_sift(self, desc: np.ndarray) -> np.ndarray:
        """Aggregate variable-length descriptors into a fixed vector."""
        if self.aggregation == "vlad" and self.vlad_codebook is not None:
            return self._vlad(desc)
        # mean pooling fallback (also used when aggregation == "mean")
        if desc.shape[0] == 0:
            return np.zeros(self.descriptor_dim, dtype=np.float32)
        vec = desc.mean(axis=0)
        # L2 normalize for scale invariance.
        norm = np.linalg.norm(vec) + 1e-8
        return (vec / norm).astype(np.float32)

    def _vlad(self, desc: np.ndarray) -> np.ndarray:
        """VLAD encoding against the pre-fit codebook."""
        k = self.vlad_clusters
        d = self.descriptor_dim
        vlad = np.zeros((k, d), dtype=np.float32)
        if desc.shape[0] > 0:
            # Hard-assign each descriptor to nearest center.
            # dists: (N, k)
            dists = (
                np.sum(desc ** 2, axis=1, keepdims=True)
                - 2.0 * desc @ self.vlad_codebook.T
                + np.sum(self.vlad_codebook ** 2, axis=1, keepdims=True).T
            )
            assignments = np.argmin(dists, axis=1)
            for i in range(k):
                members = desc[assignments == i]
                if members.shape[0] > 0:
                    vlad[i] = (members - self.vlad_codebook[i]).sum(axis=0)
        vlad = vlad.flatten()
        # Power normalization + global L2 (standard VLAD post-processing).
        vlad = np.sign(vlad) * np.sqrt(np.abs(vlad))
        norm = np.linalg.norm(vlad) + 1e-8
        return (vlad / norm).astype(np.float32)

    # ---- GLCM ----------------------------------------------------------
    def _glcm_features(self, gray: np.ndarray) -> np.ndarray:
        """Average each GLCM property across all distances/angles -> (P,)."""
        # Quantize to ``levels`` gray levels for a compact co-occurrence matrix.
        q = (gray.astype(np.float32) / 255.0 * (self.glcm_levels - 1)).astype(np.uint8)
        glcm = graycomatrix(
            q,
            distances=self.glcm_distances,
            angles=self.glcm_angles_rad,
            levels=self.glcm_levels,
            symmetric=True,
            normed=True,
        )
        feats = []
        for prop in self.glcm_props:
            # graycoprops -> (n_distances, n_angles); average to a single scalar.
            feats.append(float(graycoprops(glcm, prop).mean()))
        return np.asarray(feats, dtype=np.float32)

    # ---- public API ----------------------------------------------------
    def extract(self, image_rgb: np.ndarray) -> np.ndarray:
        """Extract the full classical vector from an RGB ``uint8`` image."""
        if image_rgb.dtype != np.uint8:
            image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

        desc = self._sift_descriptors(gray)
        sift_vec = self._aggregate_sift(desc)
        glcm_vec = self._glcm_features(gray)

        vec = np.concatenate([sift_vec, glcm_vec]).astype(np.float32)
        # Replace any nan/inf defensively.
        vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
        return vec


def fit_vlad_codebook(
    image_paths: Sequence[str],
    cfg: Dict[str, Any],
    max_images: int = 200,
    max_desc_per_image: int = 200,
    save_path: Optional[str] = None,
) -> np.ndarray:
    """Fit a VLAD codebook (KMeans cluster centers) on a sample of images.

    Returns cluster centers of shape ``(vlad_clusters, descriptor_dim)``.
    Optionally caches the result to ``save_path`` (``.npy``).
    """
    from sklearn.cluster import MiniBatchKMeans

    ccfg = cfg["classical_cv"]
    k = int(ccfg["vlad_clusters"])
    seed = int(cfg["project"]["seed"])

    if save_path and os.path.exists(save_path):
        return np.load(save_path)

    extractor = ClassicalCVExtractor(cfg, vlad_codebook=None)
    rng = np.random.default_rng(seed)
    sample = list(image_paths)
    rng.shuffle(sample)
    sample = sample[:max_images]

    all_desc: List[np.ndarray] = []
    for p in sample:
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        desc = extractor._sift_descriptors(gray)
        if desc.shape[0] > 0:
            if desc.shape[0] > max_desc_per_image:
                idx = rng.choice(desc.shape[0], max_desc_per_image, replace=False)
                desc = desc[idx]
            all_desc.append(desc)

    if not all_desc:
        # Degenerate fallback: zero codebook (extractor will then yield zeros).
        centers = np.zeros((k, extractor.descriptor_dim), dtype=np.float32)
    else:
        stacked = np.concatenate(all_desc, axis=0)
        km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3, batch_size=256)
        km.fit(stacked)
        centers = km.cluster_centers_.astype(np.float32)

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        np.save(save_path, centers)
    return centers


# ===========================================================================
# Projection module (nn.Module)
# ===========================================================================
class ClassicalProjector(nn.Module):
    """Project the flat classical feature vector to a spatial feature map.

    Input : (B, feature_dim)
    Output: (B, out_channels, H, W)

    A small FC stack maps the vector to ``out_channels * H * W`` which is then
    reshaped to a spatial map and refined with a 3x3 conv, matching the
    backbone's spatial resolution prior to GAIN fusion.
    """

    def __init__(
        self,
        feature_dim: int,
        out_channels: int,
        spatial_size: int,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.spatial_size = spatial_size

        hidden = max(out_channels, 256)
        self.fc = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_channels * spatial_size * spatial_size),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        x = self.fc(x)
        x = x.view(b, self.out_channels, self.spatial_size, self.spatial_size)
        x = self.refine(x)
        return x
