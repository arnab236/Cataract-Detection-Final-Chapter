"""Entry point — runs the full training pipeline end to end:

  1. Load config, seed everything, resolve device & logger.
  2. (Optionally) split raw/ into processed/{train,val,test}/{class}.
  3. Fit/load the VLAD codebook for the SIFT stream.
  4. Build datasets and dataloaders.
  5. Build the CataractClassifier and train with validation + early stopping.
  6. Evaluate the best model on the test split, save metrics/plots and a few
     Grad-CAM visualizations.

Usage:
    python train_pipeline.py --config configs/config.yaml
    python train_pipeline.py --config configs/config.yaml --resplit
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from src.data.dataset import CataractDataset, _IMG_EXTS, _list_images
from src.data.preprocessing import build_eval_transforms, build_train_transforms
from src.models.classical_cv import fit_vlad_codebook
from src.models.classifier import build_model
from src.training.evaluate import evaluate_model
from src.training.train import Trainer
from src.utils.helpers import (
    count_parameters,
    get_device,
    load_checkpoint,
    load_config,
    seed_everything,
)
from src.utils.logger import get_logger
from src.utils.visualize import plot_training_history, save_gradcam_visualization


# ---------------------------------------------------------------------------
# Data splitting
# ---------------------------------------------------------------------------
def _gather_raw(raw_dir: str, class_names: List[str]) -> Tuple[List[str], List[int]]:
    paths: List[str] = []
    labels: List[int] = []
    for label, cls in enumerate(class_names):
        cls_dir = os.path.join(raw_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
        for f in sorted(os.listdir(cls_dir)):
            if os.path.splitext(f)[1].lower() in _IMG_EXTS:
                paths.append(os.path.join(cls_dir, f))
                labels.append(label)
    return paths, labels


def prepare_splits(cfg: Dict, logger, force: bool = False) -> None:
    """Create processed/{train,val,test}/{class} from raw/ via stratified split."""
    raw_dir = cfg["data"]["raw_dir"]
    processed_dir = cfg["data"]["processed_dir"]
    class_names = list(cfg["data"]["class_names"])
    seed = int(cfg["project"]["seed"])

    train_dir = os.path.join(processed_dir, "train")
    already = os.path.isdir(train_dir) and len(_list_images(train_dir, class_names)) > 0
    if already and not force:
        logger.info("Processed splits already exist; skipping split (use --resplit to redo).")
        return

    paths, labels = _gather_raw(raw_dir, class_names)
    if not paths:
        raise RuntimeError(
            f"No raw images found under '{raw_dir}/<class>'. "
            f"Expected class folders: {class_names}."
        )

    val_split = float(cfg["data"]["val_split"])
    test_split = float(cfg["data"]["test_split"])

    # First carve out test, then split remainder into train/val.
    p_trainval, p_test, y_trainval, y_test = train_test_split(
        paths, labels, test_size=test_split, stratify=labels, random_state=seed
    )
    rel_val = val_split / (1.0 - test_split)
    p_train, p_val, y_train, y_val = train_test_split(
        p_trainval, y_trainval, test_size=rel_val, stratify=y_trainval, random_state=seed
    )

    splits = {"train": (p_train, y_train), "val": (p_val, y_val), "test": (p_test, y_test)}
    for split, (sp, sy) in splits.items():
        for cls in class_names:
            os.makedirs(os.path.join(processed_dir, split, cls), exist_ok=True)
        for src_path, lbl in zip(sp, sy):
            dst = os.path.join(
                processed_dir, split, class_names[lbl], os.path.basename(src_path)
            )
            shutil.copy2(src_path, dst)
        logger.info(f"  {split}: {len(sp)} images")
    logger.info("Data split complete.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Train the cataract classifier.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--resplit", action="store_true", help="Force re-split of raw data.")
    parser.add_argument(
        "--num-viz", type=int, default=6, help="Grad-CAM samples to save after training."
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg["project"]["seed"]))
    device = get_device(cfg["project"]["device"])
    logger = get_logger(log_dir=cfg["output"]["log_dir"])
    logger.info(f"Config: {args.config} | device: {device}")

    # 1. Data splits.
    prepare_splits(cfg, logger, force=args.resplit)

    processed_dir = cfg["data"]["processed_dir"]
    class_names = list(cfg["data"]["class_names"])

    # 2. VLAD codebook (fit on training images if SIFT aggregation is VLAD).
    codebook = None
    if cfg["classical_cv"]["sift_aggregation"].lower() == "vlad":
        cache_dir = cfg["data"]["cache_dir"]
        os.makedirs(cache_dir, exist_ok=True)
        cb_path = os.path.join(cache_dir, "vlad_codebook.npy")
        train_paths = [p for p, _ in _list_images(os.path.join(processed_dir, "train"), class_names)]
        logger.info("Fitting/loading VLAD codebook ...")
        codebook = fit_vlad_codebook(train_paths, cfg, save_path=cb_path)
        logger.info(f"VLAD codebook ready: {codebook.shape}")

    # 3. Datasets & loaders.
    train_ds = CataractDataset(
        os.path.join(processed_dir, "train"), cfg, build_train_transforms(cfg), codebook
    )
    val_ds = CataractDataset(
        os.path.join(processed_dir, "val"), cfg, build_eval_transforms(cfg), codebook
    )
    test_ds = CataractDataset(
        os.path.join(processed_dir, "test"), cfg, build_eval_transforms(cfg), codebook
    )
    logger.info(f"Train dist: {train_ds.class_distribution()}")
    logger.info(f"Val dist:   {val_ds.class_distribution()}")
    logger.info(f"Test dist:  {test_ds.class_distribution()}")
    logger.info(f"Classical feature dim: {train_ds.feature_dim}")

    bs = int(cfg["training"]["batch_size"])
    nw = int(cfg["data"]["num_workers"])
    # drop_last avoids a size-1 final batch crashing BatchNorm1d in the projector.
    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True, num_workers=nw,
        drop_last=(len(train_ds) % bs == 1),
    )
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=nw)

    # 4. Model.
    model = build_model(cfg, train_ds.feature_dim, device)
    params = count_parameters(model)
    logger.info(
        f"Model built | total params: {params['total']:,} | "
        f"trainable: {params['trainable']:,}"
    )

    # 5. Train.
    trainer = Trainer(model, cfg, device, train_loader, val_loader, logger)
    result = trainer.fit()

    results_dir = cfg["output"]["results_dir"]
    os.makedirs(results_dir, exist_ok=True)
    plot_training_history(result["history"], os.path.join(results_dir, "training_history.png"))
    with open(os.path.join(results_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(result["history"], f, indent=2)

    # 6. Load best model and evaluate on test.
    logger.info("Loading best model for final test evaluation ...")
    load_checkpoint(result["best_path"], model, map_location=str(device))
    test_metrics = evaluate_model(
        model,
        test_loader,
        device,
        class_names=class_names,
        results_dir=results_dir,
        split_name="test",
        save_plots=True,
    )
    logger.info(f"TEST metrics: {json.dumps(test_metrics)}")

    # 7. Grad-CAM visualizations on a few test samples.
    aug = cfg["augmentation"]
    viz_dir = os.path.join(results_dir, "gradcam")
    n_viz = min(args.num_viz, len(test_ds))
    logger.info(f"Saving {n_viz} Grad-CAM visualizations to {viz_dir} ...")
    for i in range(n_viz):
        image, classical, label = test_ds[i]
        image = image.unsqueeze(0).to(device)
        classical = classical.unsqueeze(0).to(device)
        save_gradcam_visualization(
            model,
            image,
            classical,
            mean=aug["mean"],
            std=aug["std"],
            class_names=class_names,
            save_path=os.path.join(viz_dir, f"sample_{i}_true_{class_names[label]}.png"),
        )

    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()
