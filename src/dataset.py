"""
Dataset loading and GLCM feature computation for MS-GAIN.

Expected folder layout
──────────────────────
dataset/
  train/
    normal/      *.jpg / *.png / *.bmp …
    mild/
    moderate/
    severe/
  val/
    normal/ mild/ moderate/ severe/
  test/
    normal/ mild/ moderate/ severe/
"""

import warnings
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image

from skimage.feature import graycomatrix, graycoprops

# ─── GLCM settings ────────────────────────────────────────────────────────────
_DISTANCES = [1, 2, 3]
_ANGLES    = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
_PROPS     = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
GLCM_DIM   = len(_PROPS) * len(_DISTANCES) * len(_ANGLES)   # 72

# ─── Class mapping ────────────────────────────────────────────────────────────
CLASS_TO_IDX = {"normal": 0, "mild": 1, "moderate": 2, "severe": 3}
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}

# ─── ImageNet normalisation ───────────────────────────────────────────────────
_MEAN = [0.485, 0.456, 0.406]
_STD  = [0.229, 0.224, 0.225]


# ─────────────────────────────────────────────────────────────────────────────
# GLCM feature extraction
# ─────────────────────────────────────────────────────────────────────────────

def compute_glcm(pil_img: Image.Image) -> np.ndarray:
    """Return a 72-dimensional GLCM texture vector from a PIL image."""
    gray = np.array(pil_img.convert("L"))
    # Quantise to 16 levels to keep computation fast
    gray_q = (gray // 16).astype(np.uint8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        glcm = graycomatrix(
            gray_q,
            distances=_DISTANCES,
            angles=_ANGLES,
            levels=16,
            symmetric=True,
            normed=True,
        )
    feats = []
    for prop in _PROPS:
        feats.extend(graycoprops(glcm, prop).flatten().tolist())
    return np.array(feats, dtype=np.float32)   # shape (72,)


# ─────────────────────────────────────────────────────────────────────────────
# Transforms
# ─────────────────────────────────────────────────────────────────────────────

def build_transforms(split: str, img_size: int = 224) -> transforms.Compose:
    if split == "train":
        return transforms.Compose([
            transforms.Resize((img_size + 24, img_size + 24)),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.25, hue=0.06),
            transforms.RandomGrayscale(p=0.04),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
            transforms.ToTensor(),
            transforms.Normalize(_MEAN, _STD),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.08)),
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(_MEAN, _STD),
    ])


_PIL_RESIZE = {sz: transforms.Resize((sz, sz)) for sz in [224]}


def _pil_resize(img: Image.Image, sz: int) -> Image.Image:
    return transforms.Resize((sz, sz))(img)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class CataractDataset(Dataset):
    def __init__(self, data_dir: str, split: str = "train", img_size: int = 224):
        self.split = split
        self.img_size = img_size
        self.transform = build_transforms(split, img_size)

        split_dir = Path(data_dir) / split
        if not split_dir.exists():
            raise FileNotFoundError(
                f"Split folder not found: {split_dir}\n"
                f"Create it and populate with sub-folders: normal/, mild/, moderate/, severe/"
            )

        self.samples: list[tuple[Path, int]] = []
        for cls, idx in CLASS_TO_IDX.items():
            cls_dir = split_dir / cls
            if not cls_dir.exists():
                continue
            for p in cls_dir.iterdir():
                if p.suffix.lower() in _EXTS:
                    self.samples.append((p, idx))

        if not self.samples:
            raise RuntimeError(
                f"No images found under {split_dir}.\n"
                "Place images in sub-folders: normal/, mild/, moderate/, severe/"
            )

        dist = Counter(idx for _, idx in self.samples)
        print(f"[{split}] {len(self.samples)} images")
        for idx, cnt in sorted(dist.items()):
            print(f"  {IDX_TO_CLASS[idx]:>8}: {cnt}")

    # ── helpers ───────────────────────────────────────────────────────────

    def class_weights(self) -> torch.Tensor:
        """Inverse-frequency weights per class (for loss weighting)."""
        n = len(self.samples)
        counts = Counter(idx for _, idx in self.samples)
        w = torch.zeros(len(CLASS_TO_IDX))
        for i in range(len(CLASS_TO_IDX)):
            w[i] = n / (len(CLASS_TO_IDX) * max(counts.get(i, 1), 1))
        return w

    def sample_weights(self) -> list[float]:
        """Per-sample weights for WeightedRandomSampler."""
        cw = self.class_weights()
        return [cw[idx].item() for _, idx in self.samples]

    # ── Dataset interface ─────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        path, label = self.samples[i]
        img = Image.open(path).convert("RGB")

        # GLCM on a standardised 224-px PIL image (no augmentation)
        glcm_img = _pil_resize(img, self.img_size)
        glcm = compute_glcm(glcm_img)

        img_t = self.transform(img)
        return img_t, torch.from_numpy(glcm), torch.tensor(label, dtype=torch.long)


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────────────────────────────────────

def build_loader(
    data_dir: str,
    split: str,
    batch_size: int = 16,
    img_size: int = 224,
    num_workers: int = 0,
    balanced: bool = True,
) -> DataLoader:
    ds = CataractDataset(data_dir, split, img_size)

    if split == "train" and balanced:
        sw = ds.sample_weights()
        sampler = WeightedRandomSampler(sw, num_samples=len(sw), replacement=True)
        return DataLoader(
            ds, batch_size=batch_size, sampler=sampler,
            num_workers=num_workers, pin_memory=(num_workers > 0),
        )

    return DataLoader(
        ds, batch_size=batch_size, shuffle=(split == "train"),
        num_workers=num_workers, pin_memory=(num_workers > 0),
    )
