"""
Comprehensive evaluation of a trained MS-GAIN model.

Outputs (saved to results/)
────────────────────────────
  metrics_report.txt          — per-class precision / recall / F1 + summary
  confusion_matrix.png        — normalised heat-map
  roc_curves.png              — one-vs-rest ROC per class
  metrics_summary.json        — machine-readable numbers

Usage
-----
  python src/evaluate.py                          # evaluates on test split
  python src/evaluate.py --split val              # evaluate on val split
  python src/evaluate.py --ckpt path/to/model.pth
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")           # non-interactive backend — safe on Windows
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    f1_score,
    precision_score,
    recall_score,
)

sys.path.insert(0, str(Path(__file__).parent))
from config import Config
from dataset import build_loader, GLCM_DIM, IDX_TO_CLASS
from model import MSGAIN

CLASS_NAMES = ["normal", "mild", "moderate", "severe"]


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(model, loader, device):
    """Return (all_labels, all_preds, all_probs) across the entire loader."""
    model.eval()
    labels_list, preds_list, probs_list = [], [], []

    for imgs, glcm, labels in loader:
        imgs   = imgs.to(device, non_blocking=True)
        glcm   = glcm.to(device, non_blocking=True)
        logits = model(imgs, glcm)
        probs  = F.softmax(logits, dim=1).cpu().numpy()
        preds  = logits.argmax(1).cpu().numpy()
        labels_list.extend(labels.numpy())
        preds_list.extend(preds)
        probs_list.append(probs)

    return (
        np.array(labels_list),
        np.array(preds_list),
        np.concatenate(probs_list, axis=0),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, save_path):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Confusion Matrix", fontsize=14, fontweight="bold")

    for ax, data, title, fmt in zip(
        axes,
        [cm, cm_norm],
        ["Raw counts", "Normalised (row = true class)"],
        ["d", ".2f"],
    ):
        im = ax.imshow(data, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, shrink=0.85)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_yticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right")
        ax.set_yticklabels(CLASS_NAMES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        thresh = data.max() / 2.0
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                val = data[i, j]
                txt = f"{val:{fmt}}"
                ax.text(j, i, txt, ha="center", va="center",
                        color="white" if val > thresh else "black", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Confusion matrix → {save_path}")


def plot_roc_curves(y_true, y_prob, save_path):
    """One-vs-rest ROC curve for each class."""
    n_classes = y_prob.shape[1]
    fig, ax = plt.subplots(figsize=(8, 6))
    colours = ["#1D9E75", "#378ADD", "#D85A30", "#EF9F27"]

    for i, (cls, col) in enumerate(zip(CLASS_NAMES, colours)):
        y_bin = (y_true == i).astype(int)
        if y_bin.sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin, y_prob[:, i])
        auc = roc_auc_score(y_bin, y_prob[:, i])
        ax.plot(fpr, tpr, label=f"{cls}  AUC={auc:.3f}", color=col, lw=2)

    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (One-vs-Rest)", fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ROC curves → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Report
# ─────────────────────────────────────────────────────────────────────────────

def build_report(y_true, y_pred, y_prob) -> dict:
    """Compute all metrics; return as dict and print summary."""
    n = len(CLASS_NAMES)

    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0)

    # Per-class metrics
    prec  = precision_score(y_true, y_pred, average=None, zero_division=0)
    rec   = recall_score   (y_true, y_pred, average=None, zero_division=0)
    f1    = f1_score       (y_true, y_pred, average=None, zero_division=0)

    # AUC
    aucs = {}
    for i, cls in enumerate(CLASS_NAMES):
        y_bin = (y_true == i).astype(int)
        if y_bin.sum() > 0:
            aucs[cls] = float(roc_auc_score(y_bin, y_prob[:, i]))

    # Binary cataract vs normal sensitivity / specificity / FNR
    c_true = (y_true > 0).astype(int)
    c_pred = (y_pred > 0).astype(int)
    TP = int(((c_pred == 1) & (c_true == 1)).sum())
    FN = int(((c_pred == 0) & (c_true == 1)).sum())
    TN = int(((c_pred == 0) & (c_true == 0)).sum())
    FP = int(((c_pred == 1) & (c_true == 0)).sum())

    sensitivity   = TP / max(TP + FN, 1)
    specificity   = TN / max(TN + FP, 1)
    fnr           = FN / max(TP + FN, 1)   # false-negative rate
    fpr_bin       = FP / max(TN + FP, 1)
    overall_acc   = float((y_true == y_pred).mean())
    macro_f1      = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1   = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    summary = {
        "overall_accuracy": overall_acc,
        "macro_f1":          macro_f1,
        "weighted_f1":       weighted_f1,
        "cataract_sensitivity":  sensitivity,
        "cataract_specificity":  specificity,
        "false_negative_rate":   fnr,
        "false_positive_rate":   fpr_bin,
        "TP": TP, "FN": FN, "TN": TN, "FP": FP,
        "per_class": {
            cls: {"precision": float(prec[i]), "recall": float(rec[i]),
                  "f1": float(f1[i]), "auc": aucs.get(cls, None)}
            for i, cls in enumerate(CLASS_NAMES)
        },
    }

    # Print
    sep = "=" * 65
    print(f"\n{sep}")
    print("  EVALUATION REPORT")
    print(sep)
    print(report)
    print(sep)
    print(f"  Overall accuracy        : {overall_acc:.4f}")
    print(f"  Macro F1                : {macro_f1:.4f}")
    print(f"  Weighted F1             : {weighted_f1:.4f}")
    print()
    print(f"  -- Binary: Cataract vs Normal --")
    print(f"  Sensitivity (recall)    : {sensitivity:.4f}")
    print(f"  Specificity             : {specificity:.4f}")
    print(f"  False Negative Rate     : {fnr:.4f}  (lower is better)")
    print(f"  False Positive Rate     : {fpr_bin:.4f}")
    print(f"  TP={TP}  FN={FN}  TN={TN}  FP={FP}")
    print()
    print("  -- AUC (one-vs-rest) --")
    for cls, auc in aucs.items():
        print(f"  {cls:>8}: {auc:.4f}")
    print(sep)

    return report, summary


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(cfg: Config, ckpt_path: str, split: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Path(cfg.results_dir).mkdir(parents=True, exist_ok=True)

    # Load model
    model = MSGAIN(
        num_classes = cfg.num_classes,
        glcm_dim    = GLCM_DIM,
        branch_ch   = cfg.branch_channels,
        hidden_ch   = cfg.hidden_channels,
        dropout     = 0.0,   # no dropout during eval
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded checkpoint: {ckpt_path}  (epoch {ckpt.get('epoch', '?')})")

    # Data
    loader = build_loader(cfg.data_dir, split, cfg.batch_size,
                          cfg.img_size, cfg.num_workers, balanced=False)

    # Inference
    print(f"Running inference on '{split}' split …")
    y_true, y_pred, y_prob = run_inference(model, loader, device)

    # Metrics
    report_str, summary = build_report(y_true, y_pred, y_prob)

    results_path = Path(cfg.results_dir)

    # Save text report
    rpt_file = results_path / f"metrics_report_{split}.txt"
    with open(rpt_file, "w") as f:
        f.write(report_str + "\n\n")
        f.write(json.dumps(summary, indent=2))
    print(f"  Text report → {rpt_file}")

    # Save JSON summary
    json_file = results_path / f"metrics_summary_{split}.json"
    with open(json_file, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  JSON summary → {json_file}")

    # Plots
    plot_confusion_matrix(y_true, y_pred,
                          results_path / f"confusion_matrix_{split}.png")
    plot_roc_curves(y_true, y_prob,
                    results_path / f"roc_curves_{split}.png")

    print("\nEvaluation complete.")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt",    default="checkpoints/best_model.pth")
    p.add_argument("--split",   default="test", choices=["train", "val", "test"])
    p.add_argument("--data_dir",default=None)
    p.add_argument("--device",  default=None)
    args = p.parse_args()

    cfg = Config()
    if args.data_dir: cfg.data_dir = args.data_dir
    if args.device:   cfg.device   = args.device

    main(cfg, args.ckpt, args.split)
