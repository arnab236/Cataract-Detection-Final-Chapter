"""
Split a raw, unsplit dataset into train/val/test folders.

Input layout (you provide this):
    raw/
        cataract/ *.jpg
        normal/   *.jpg
  (or for severity)
    raw/
        mild/ ...
        moderate/ ...
        severe/ ...

Output layout (created here):
    data/<binary|severity>/{train,val,test}/<class>/*.jpg

Usage:
    python scripts/prepare_data.py --src path/to/raw --task binary
    python scripts/prepare_data.py --src path/to/raw --task severity --val 0.15 --test 0.15
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Folder with <class>/ subfolders")
    ap.add_argument("--task", choices=["binary", "severity"], required=True)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--move", action="store_true", help="Move instead of copy")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    src = Path(args.src)
    dst_root = ROOT / "data" / args.task

    classes = [d.name for d in sorted(src.iterdir()) if d.is_dir()]
    print(f"Found classes: {classes}")

    for cname in classes:
        files = [p for p in (src / cname).iterdir() if p.suffix.lower() in IMG_EXTS]
        rng.shuffle(files)
        n = len(files)
        n_test = int(n * args.test)
        n_val = int(n * args.val)
        splits = {
            "test": files[:n_test],
            "val": files[n_test:n_test + n_val],
            "train": files[n_test + n_val:],
        }
        for split, items in splits.items():
            out_dir = dst_root / split / cname
            out_dir.mkdir(parents=True, exist_ok=True)
            for p in items:
                target = out_dir / p.name
                if args.move:
                    shutil.move(str(p), target)
                else:
                    shutil.copy2(p, target)
        print(f"  {cname}: train={len(splits['train'])} "
              f"val={len(splits['val'])} test={len(splits['test'])}")

    print(f"\nDone -> {dst_root}")


if __name__ == "__main__":
    main()
