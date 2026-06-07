"""
Evaluation entry point — produces accuracy, precision, recall, F1, confusion
matrix, ROC-AUC and a full classification report on the TEST split.

Usage:
    python evaluate.py --task binary
    python evaluate.py --task severity

Outputs (under outputs/):
    results/metrics_<task>.json     headline metrics
    results/metrics_<task>.txt      sklearn classification report
    figures/confusion_<task>.png    confusion matrix heatmap
    figures/roc_<task>.png          ROC curve (binary only)
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from config import (cfg, BINARY_CLASSES, SEVERITY_CLASSES,
                    BINARY_DATA_DIR, SEVERITY_DATA_DIR,
                    MODEL_DIR, RESULTS_DIR, FIGURE_DIR)
from src.utils import get_device, load_checkpoint
from src.dataset import build_dataloaders
from src.model import build_model
from src.engine import predict_loader
from src.metrics import (compute_metrics, plot_confusion_matrix, plot_roc,
                         save_metrics_json, pretty_print)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["binary", "severity"], default="binary")
    ap.add_argument("--split", default="test", choices=["test", "val", "train"])
    ap.add_argument("--cpu", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    device = get_device("cpu" if args.cpu else cfg.device)

    if args.task == "binary":
        data_dir, class_names = BINARY_DATA_DIR, BINARY_CLASSES
    else:
        data_dir, class_names = SEVERITY_DATA_DIR, SEVERITY_CLASSES
    num_classes = len(class_names)

    ckpt_path = MODEL_DIR / f"cataract_{args.task}_best.pt"
    if not ckpt_path.exists():
        raise SystemExit(f"No checkpoint at {ckpt_path}. Train first with train.py.")

    model = build_model(cfg, num_classes=num_classes).to(device)
    ckpt = load_checkpoint(ckpt_path, model, map_location=device)
    threshold = ckpt.get("decision_threshold", 0.5)
    print(f"Loaded {ckpt_path} | decision_threshold={threshold}")

    loaders = build_dataloaders(data_dir, class_names, cfg.batch_size,
                                cfg.num_workers, balance=False)
    if args.split not in loaders:
        raise SystemExit(f"No '{args.split}' split under {data_dir}.")

    y_true, y_pred_argmax, y_prob = predict_loader(model, loaders[args.split], device)

    if num_classes == 2:
        # Use the recall-tuned threshold to minimise false negatives.
        pos_prob = y_prob[:, 1]
        y_pred = (pos_prob >= threshold).astype(int)
        metrics = compute_metrics(y_true, y_pred, pos_prob, class_names, positive_index=1)
        plot_roc(y_true, pos_prob, FIGURE_DIR / f"roc_{args.task}.png",
                 title=f"ROC — {args.task}")
    else:
        y_pred = y_pred_argmax
        metrics = compute_metrics(y_true, y_pred, None, class_names)

    plot_confusion_matrix(metrics["confusion_matrix"], class_names,
                          FIGURE_DIR / f"confusion_{args.task}.png",
                          title=f"Confusion Matrix — {args.task}")
    save_metrics_json(metrics, RESULTS_DIR / f"metrics_{args.task}.json")
    pretty_print(metrics, title=f"TEST metrics — {args.task} ({args.split} split)")

    print(f"\nSaved: {RESULTS_DIR/f'metrics_{args.task}.json'}")
    print(f"Saved: {FIGURE_DIR/f'confusion_{args.task}.png'}")
    if num_classes == 2:
        print(f"Saved: {FIGURE_DIR/f'roc_{args.task}.png'}")


if __name__ == "__main__":
    main()
