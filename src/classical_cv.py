"""
Classical CV stream of the architecture:  SIFT (keypoints) + GLCM (texture).

This module turns a single RGB image into a FIXED-LENGTH feature vector that the
deep network can fuse with its learned features.  Because SIFT produces a variable
number of keypoints, we aggregate the descriptors into fixed statistics (a light
"bag-of-features" style summary), and GLCM already yields a fixed set of Haralick
texture properties.

Everything here is pure NumPy / OpenCV / scikit-image — no gradients.
"""
from __future__ import annotations

import numpy as np
import cv2
from skimage.feature import graycomatrix, graycoprops

from config import cfg


# --------------------------------------------------------------------------- #
# SIFT
# --------------------------------------------------------------------------- #
_SIFT = cv2.SIFT_create()


def _sift_descriptor(gray: np.ndarray, out_dim: int) -> np.ndarray:
    """
    Detect SIFT keypoints and aggregate their 128-D descriptors into a fixed
    `out_dim` vector using mean + std pooling (robust to keypoint count).

    Returns a vector of length `out_dim`.
    """
    keypoints, descriptors = _SIFT.detectAndCompute(gray, None)

    if descriptors is None or len(descriptors) == 0:
        return np.zeros(out_dim, dtype=np.float32)

    # descriptors: (n_keypoints, 128)
    mean = descriptors.mean(axis=0)        # (128,)
    std = descriptors.std(axis=0)          # (128,)
    # Also encode how many keypoints were found (a cue for lens texture richness).
    kp_count = np.array([min(len(keypoints), 1000) / 1000.0], dtype=np.float32)

    pooled = np.concatenate([mean, std, kp_count]).astype(np.float32)  # 257-D

    # Resize to the requested output dimension (interpolate / truncate / pad).
    if pooled.shape[0] == out_dim:
        return pooled
    if pooled.shape[0] > out_dim:
        return pooled[:out_dim]
    out = np.zeros(out_dim, dtype=np.float32)
    out[: pooled.shape[0]] = pooled
    return out


# --------------------------------------------------------------------------- #
# GLCM  (Gray-Level Co-occurrence Matrix -> Haralick texture features)
# --------------------------------------------------------------------------- #
_GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")


def _glcm_features(gray: np.ndarray) -> np.ndarray:
    """
    Compute Haralick texture properties over several distances and angles.
    Returns a flat vector of length 6 * n_distances * n_angles.
    """
    # quantise to 32 grey levels to keep the co-occurrence matrix compact & stable
    levels = 32
    q = (gray.astype(np.float32) / 256.0 * levels).astype(np.uint8)
    q = np.clip(q, 0, levels - 1)

    glcm = graycomatrix(
        q,
        distances=list(cfg.glcm_distances),
        angles=list(cfg.glcm_angles),
        levels=levels,
        symmetric=True,
        normed=True,
    )  # shape: (levels, levels, n_distances, n_angles)

    feats = []
    for prop in _GLCM_PROPS:
        vals = graycoprops(glcm, prop)        # (n_distances, n_angles)
        feats.append(vals.flatten())
    return np.concatenate(feats).astype(np.float32)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def extract_classical_features(image_bgr_or_rgb: np.ndarray) -> np.ndarray:
    """
    Given an HxWx3 uint8 image (any channel order), return the fixed-length
    classical feature vector  =  [ SIFT pooled | GLCM Haralick ].

    Length == cfg.classical_feature_dim.
    """
    if image_bgr_or_rgb.ndim == 3:
        gray = cv2.cvtColor(image_bgr_or_rgb, cv2.COLOR_RGB2GRAY)
    else:
        gray = image_bgr_or_rgb

    sift_vec = _sift_descriptor(gray, cfg.sift_n_features)
    glcm_vec = _glcm_features(gray)

    feat = np.concatenate([sift_vec, glcm_vec]).astype(np.float32)
    # Replace any nan/inf that GLCM correlation can occasionally produce.
    feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
    return feat


if __name__ == "__main__":
    # quick smoke test
    dummy = (np.random.rand(224, 224, 3) * 255).astype(np.uint8)
    f = extract_classical_features(dummy)
    print(f"classical feature vector length = {f.shape[0]} (expected {cfg.classical_feature_dim})")
