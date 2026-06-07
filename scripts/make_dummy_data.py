"""
Generate SYNTHETIC eye images so you can run the whole pipeline end-to-end
before downloading a real dataset.  Normal eyes get a clear dark pupil; cataract
eyes get a cloudy/whitish lens whose opacity grows with severity.

    python scripts/make_dummy_data.py --per-class 60

This is ONLY for smoke-testing the code path. Replace with a real dataset
(see data/README.md) for meaningful accuracy.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import cv2

ROOT = Path(__file__).resolve().parent.parent
BINARY = ROOT / "data" / "binary"
SEVERITY = ROOT / "data" / "severity"

rng = np.random.default_rng(0)


def make_eye(cloudiness: float) -> np.ndarray:
    """cloudiness in [0,1]: 0 = clear pupil (normal), 1 = dense white cataract."""
    size = 224
    img = np.full((size, size, 3), 210, dtype=np.uint8)  # skin-ish background
    cx, cy = size // 2, size // 2
    # sclera (white of the eye)
    cv2.ellipse(img, (cx, cy), (90, 55), 0, 0, 360, (245, 240, 235), -1)
    # iris
    iris_color = (90 + rng.integers(0, 60), 70 + rng.integers(0, 50), 50)
    cv2.circle(img, (cx, cy), 45, tuple(int(c) for c in iris_color), -1)
    # pupil: dark when clear, white/cloudy when cataract
    pupil_val = int(30 + cloudiness * 200)
    cloud = (pupil_val, pupil_val, pupil_val + int(cloudiness * 20))
    cv2.circle(img, (cx, cy), 22, cloud, -1)
    if cloudiness > 0.05:
        overlay = img.copy()
        cv2.circle(overlay, (cx, cy), 30, (235, 235, 240), -1)
        img = cv2.addWeighted(overlay, cloudiness * 0.6, img, 1 - cloudiness * 0.6, 0)
    # texture / noise
    noise = rng.normal(0, 8, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def dump(split_root: Path, class_name: str, n: int, cloud_range):
    out = split_root / class_name
    out.mkdir(parents=True, exist_ok=True)
    lo, hi = cloud_range
    for i in range(n):
        c = float(rng.uniform(lo, hi))
        img = make_eye(c)
        cv2.imwrite(str(out / f"{class_name}_{i:04d}.jpg"), img)


def split_counts(total):
    tr = int(total * 0.7)
    va = int(total * 0.15)
    te = total - tr - va
    return tr, va, te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=60)
    args = ap.parse_args()
    n = args.per_class
    tr, va, te = split_counts(n)

    # ---- binary ----
    for split, count in (("train", tr), ("val", va), ("test", te)):
        dump(BINARY / split, "normal", count, (0.0, 0.05))
        dump(BINARY / split, "cataract", count, (0.35, 1.0))
    print(f"Binary data written under {BINARY}")

    # ---- severity ----
    for split, count in (("train", tr), ("val", va), ("test", te)):
        dump(SEVERITY / split, "mild", count, (0.30, 0.50))
        dump(SEVERITY / split, "moderate", count, (0.50, 0.75))
        dump(SEVERITY / split, "severe", count, (0.75, 1.0))
    print(f"Severity data written under {SEVERITY}")
    print("\nNote: these are synthetic placeholders. Swap in a real dataset for real results.")


if __name__ == "__main__":
    main()
