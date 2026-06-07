"""Evaluation: compute classification metrics and save plots/JSON.

Exposes :func:`evaluate_model` (used during training for validation and as the
final test evaluation) plus a standalone CLI entry point.

Metrics: accuracy, precision, recall, F1, ROC-AUC, plus a confusion-matrix plot
and a ROC-curve plot saved to ``outputs/results/``.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Headless-safe matplotlib backend.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@torch.no_grad()
def _collect_predictions(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference over a loader; return (y_true, y_pred, y_prob_pos)."""
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    y_prob: List[float] = []
    for images, classical, labels in loader:
        images = images.to(device)
        classical = classical.to(device)
        logits = model(images, classical)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(preds.cpu().numpy().tolist())
        y_prob.extend(probs[:, 1].cpu().numpy().tolist())  # P(cataract)
    return np.array(y_true), np.array(y_pred), np.array(y_prob)


def _safe_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """ROC-AUC guarded against single-class batches."""
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: List[str],
    results_dir: str | None = None,
    split_name: str = "val",
    save_plots: bool = False,
) -> Dict[str, Any]:
    """Compute metrics; optionally save confusion-matrix and ROC plots + JSON."""
    y_true, y_pred, y_prob = _collect_predictions(model, loader, device)

    metrics: Dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": _safe_auc(y_true, y_prob),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "n_samples": int(len(y_true)),
    }

    if save_plots and results_dir:
        os.makedirs(results_dir, exist_ok=True)
        _plot_confusion_matrix(
            np.array(metrics["confusion_matrix"]),
            class_names,
            os.path.join(results_dir, f"confusion_matrix_{split_name}.png"),
        )
        if not np.isnan(metrics["roc_auc"]):
            _plot_roc_curve(
                y_true,
                y_prob,
                metrics["roc_auc"],
                os.path.join(results_dir, f"roc_curve_{split_name}.png"),
            )
        with open(
            os.path.join(results_dir, f"metrics_{split_name}.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(metrics, f, indent=2)

    return metrics


def _plot_confusion_matrix(cm: np.ndarray, class_names: List[str], save_path: str) -> None:
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=False,
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def _plot_roc_curve(
    y_true: np.ndarray, y_prob: np.ndarray, auc: float, save_path: str
) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"ROC (AUC = {auc:.3f})", color="#1f77b4")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Standalone CLI
# ---------------------------------------------------------------------------
def _cli() -> None:
    import numpy as _np  # local alias for clarity

    from ..data.dataset import CataractDataset
    from ..data.preprocessing import build_eval_transforms
    from ..models.classifier import build_model
    from ..utils.helpers import get_device, load_checkpoint, load_config

    parser = argparse.ArgumentParser(description="Evaluate a trained cataract model.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--checkpoint", required=True, help="Path to .pth checkpoint")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg["project"]["device"])

    # Load VLAD codebook if present.
    codebook = None
    cb_path = os.path.join(cfg["data"]["cache_dir"], "vlad_codebook.npy")
    if cfg["classical_cv"]["sift_aggregation"].lower() == "vlad" and os.path.exists(cb_path):
        codebook = _np.load(cb_path)

    split_dir = os.path.join(cfg["data"]["processed_dir"], args.split)
    ds = CataractDataset(split_dir, cfg, build_eval_transforms(cfg), vlad_codebook=codebook)
    loader = DataLoader(
        ds,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
    )

    model = build_model(cfg, ds.feature_dim, device)
    load_checkpoint(args.checkpoint, model, map_location=str(device))

    metrics = evaluate_model(
        model,
        loader,
        device,
        class_names=cfg["data"]["class_names"],
        results_dir=cfg["output"]["results_dir"],
        split_name=args.split,
        save_plots=True,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    _cli()
