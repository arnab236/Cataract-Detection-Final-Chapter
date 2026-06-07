"""
Dataset + dataloaders.

Reads an ImageFolder-style directory:

    root/
        <class_a>/ *.jpg
        <class_b>/ *.jpg

For every image it returns:
    - the augmented image tensor (for the deep stream)
    - the classical CV feature vector (SIFT + GLCM)  [cached to disk]
    - the integer label

Classical features are expensive (SIFT/GLCM), so they are computed once and
cached as .npy next to a hash of the file path, then reused across epochs.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T

from config import cfg
from src.classical_cv import extract_classical_features

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# ImageNet normalisation (the backbones are pretrained on ImageNet)
_NORM_MEAN = [0.485, 0.456, 0.406]
_NORM_STD = [0.229, 0.224, 0.225]


def build_transforms(train: bool, image_size: int):
    if train:
        return T.Compose([
            T.ToPILImage(),
            T.Resize((image_size, image_size)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(15),
            T.ColorJitter(brightness=0.2, contrast=0.2),
            T.ToTensor(),
            T.Normalize(_NORM_MEAN, _NORM_STD),
        ])
    return T.Compose([
        T.ToPILImage(),
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(_NORM_MEAN, _NORM_STD),
    ])


class CataractDataset(Dataset):
    def __init__(self, root, class_names, train: bool, cache_dir: Path | None = None):
        self.root = Path(root)
        self.class_names = list(class_names)
        self.class_to_idx = {c: i for i, c in enumerate(self.class_names)}
        self.train = train
        self.transform = build_transforms(train, cfg.image_size)

        self.cache_dir = Path(cache_dir) if cache_dir else (self.root.parent / ".feat_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.samples = []  # (path, label)
        for cname in self.class_names:
            cdir = self.root / cname
            if not cdir.exists():
                continue
            for p in sorted(cdir.iterdir()):
                if p.suffix.lower() in IMG_EXTS:
                    self.samples.append((p, self.class_to_idx[cname]))

        if not self.samples:
            raise RuntimeError(
                f"No images found under {self.root} for classes {self.class_names}. "
                f"Add images or run scripts/make_dummy_data.py first."
            )

    # ----------------------------------------------------------------- #
    def _classical_cached(self, path: Path, image_rgb: np.ndarray) -> np.ndarray:
        key = hashlib.md5(str(path).encode()).hexdigest()
        cache_file = self.cache_dir / f"{key}.npy"
        if cache_file.exists():
            try:
                return np.load(cache_file)
            except Exception:
                pass
        feat = extract_classical_features(image_rgb)
        np.save(cache_file, feat)
        return feat

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (cfg.image_size, cfg.image_size))

        # classical features computed on the (resized) RGB image, then cached
        classical = self._classical_cached(path, rgb)

        img_tensor = self.transform(rgb)
        return (
            img_tensor,
            torch.from_numpy(classical).float(),
            torch.tensor(label, dtype=torch.long),
        )

    # ----------------------------------------------------------------- #
    def class_counts(self):
        counts = np.zeros(len(self.class_names), dtype=np.int64)
        for _, label in self.samples:
            counts[label] += 1
        return counts


def make_weighted_sampler(dataset: CataractDataset) -> WeightedRandomSampler:
    """Balance classes during training (helps recall on minority cataract cases)."""
    counts = dataset.class_counts()
    counts = np.maximum(counts, 1)
    class_weight = 1.0 / counts
    sample_weights = [class_weight[label] for _, label in dataset.samples]
    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )


def build_dataloaders(data_root, class_names, batch_size, num_workers, balance=True):
    """
    Expects data_root/{train,val,test}/<class>/*.jpg
    Returns dict of loaders for any split that exists.
    """
    data_root = Path(data_root)
    loaders = {}
    for split in ("train", "val", "test"):
        split_dir = data_root / split
        if not split_dir.exists():
            continue
        is_train = split == "train"
        ds = CataractDataset(split_dir, class_names, train=is_train)
        if is_train and balance:
            sampler = make_weighted_sampler(ds)
            loader = DataLoader(ds, batch_size=batch_size, sampler=sampler,
                                num_workers=num_workers, pin_memory=True)
        else:
            loader = DataLoader(ds, batch_size=batch_size, shuffle=is_train,
                                num_workers=num_workers, pin_memory=True)
        loaders[split] = loader
    return loaders
