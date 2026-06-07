"""Full model health report.

Runs a complete diagnostic of the trained Cataract-vs-Normal model and writes a
consolidated report. For every available data split (train/val/test) it computes:

  * accuracy, balanced accuracy
  * precision / recall / F1   (per-class, macro, weighted)
  * specificity (per-class)
  * ROC-AUC and PR-AUC (average precision)
  * Matthews correlation coefficient, Cohen's kappa
  * confusion matrix (raw counts + row-normalized)
  * full sklearn classification report

It also reports model-level health: total / trainable parameters, on-disk
checkpoint size, and average single-image inference latency.

Artifacts written to ``outputs/results/health/``:
  * ``health_report.json``        — every metric, machine-readable
  * ``health_report.md``          — human-readable summary tables
  * ``confusion_matrix_<split>.png``
  * ``roc_curve_<split>.png``
  * ``pr_curve_<split>.png``
  * ``roc_all_splits.png``        — overlaid ROC for all splits

Usage:
    python health_report.py
    python health_report.py --checkpoint outputs/checkpoints/best_model.pth --splits test
    python health_report.py --config configs/config.yaml --splits train val test
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.data.dataset import CataractDataset, _list_images
from src.data.preprocessing import build_eval_transforms
from src.models.classifier import build_model
from src.utils.helpers import (
    count_parameters,
    get_device,
    load_checkpoint,
    load_config,
    seed_everything,
)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
@torch.no_grad()
def _collect(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (y_true, y_pred, y_prob_positive)."""
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    y_prob: List[float] = []
    for images, classical, labels in loader:
        images = images.to(device)
        classical = classical.to(device)
        logits = model(images, classical)
        probs = torch.softmax(logits, dim=1)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(probs.argmax(dim=1).cpu().numpy().tolist())
        y_prob.extend(probs[:, 1].cpu().numpy().tolist())
    return np.array(y_true), np.array(y_pred), np.array(y_prob)


def _specificity_per_class(cm: np.ndarray) -> List[float]:
    """Specificity (true-negative rate) for each class from a confusion matrix."""
    specs: List[float] = []
    total = cm.sum()
    for i in range(cm.shape[0]):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = total - tp - fp - fn
        denom = tn + fp
        specs.append(float(tn / denom) if denom > 0 else 0.0)
    return specs


# ---------------------------------------------------------------------------
# Metrics for a single split
# ---------------------------------------------------------------------------
def compute_split_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: List[str],
) -> Dict[str, Any]:
    has_both = len(np.unique(y_true)) >= 2
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    cm_norm = cm.astype(float) / np.clip(cm.sum(axis=1, keepdims=True), 1, None)

    metrics: Dict[str, Any] = {
        "n_samples": int(len(y_true)),
        "class_support": {
            class_names[i]: int((y_true == i).sum()) for i in range(len(class_names))
        },
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if has_both else float("nan"),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both else float("nan"),
        "pr_auc": float(average_precision_score(y_true, y_prob)) if has_both else float("nan"),
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": cm_norm.tolist(),
    }

    # Per-class precision / recall / F1 / specificity.
    prec = precision_score(y_true, y_pred, average=None, labels=list(range(len(class_names))), zero_division=0)
    rec = recall_score(y_true, y_pred, average=None, labels=list(range(len(class_names))), zero_division=0)
    f1 = f1_score(y_true, y_pred, average=None, labels=list(range(len(class_names))), zero_division=0)
    spec = _specificity_per_class(cm)
    metrics["per_class"] = {
        class_names[i]: {
            "precision": float(prec[i]),
            "recall_sensitivity": float(rec[i]),
            "specificity": float(spec[i]),
            "f1": float(f1[i]),
        }
        for i in range(len(class_names))
    }

    metrics["classification_report"] = classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0, output_dict=True
    )
    return metrics


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def _plot_confusion(cm: np.ndarray, class_names: List[str], path: str, title: str) -> None:
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, cbar=False)
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(title)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def _plot_roc(y_true: np.ndarray, y_prob: np.ndarray, auc: float, path: str, title: str) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, color="#1f77b4", label=f"ROC (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(title); plt.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def _plot_pr(y_true: np.ndarray, y_prob: np.ndarray, ap: float, path: str, title: str) -> None:
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    plt.figure(figsize=(5, 4))
    plt.plot(rec, prec, color="#2ca02c", label=f"PR (AP={ap:.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title(title); plt.legend(loc="lower left")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def _plot_roc_all(curves: Dict[str, Tuple[np.ndarray, np.ndarray]], path: str) -> None:
    if not curves:
        return
    plt.figure(figsize=(6, 5))
    for split, (y_true, y_prob) in curves.items():
        if len(np.unique(y_true)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        plt.plot(fpr, tpr, label=f"{split} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC — all splits"); plt.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


# ---------------------------------------------------------------------------
# Model-level health
# ---------------------------------------------------------------------------
@torch.no_grad()
def _inference_latency(
    model: torch.nn.Module, dataset: CataractDataset, device: torch.device, n: int = 20
) -> Dict[str, float]:
    model.eval()
    n = min(n, len(dataset))
    if n == 0:
        return {"avg_ms_per_image": float("nan"), "images_per_sec": float("nan")}
    # Warm-up.
    img, cls, _ = dataset[0]
    img = img.unsqueeze(0).to(device); cls = cls.unsqueeze(0).to(device)
    for _ in range(3):
        model(img, cls)
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for i in range(n):
        img, cls, _ = dataset[i]
        img = img.unsqueeze(0).to(device); cls = cls.unsqueeze(0).to(device)
        model(img, cls)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return {
        "avg_ms_per_image": float(elapsed / n * 1000.0),
        "images_per_sec": float(n / elapsed),
    }


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------
def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return "n/a" if v != v else f"{v:.4f}"  # NaN guard
    return str(v)


def render_markdown(report: Dict[str, Any], class_names: List[str]) -> str:
    lines: List[str] = ["# Model Health Report", ""]
    meta = report["meta"]
    lines += [
        f"- **Checkpoint:** `{meta['checkpoint']}`",
        f"- **Checkpoint trained epoch:** {meta.get('epoch', 'n/a')}",
        f"- **Device:** {meta['device']}",
        f"- **Generated:** {meta['timestamp']}",
        "",
        "## Model",
        f"- Total parameters: **{meta['params_total']:,}**",
        f"- Trainable parameters: **{meta['params_trainable']:,}**",
        f"- Checkpoint size: **{meta['checkpoint_mb']:.2f} MB**",
        f"- Avg inference latency: **{_fmt(meta['latency']['avg_ms_per_image'])} ms/image** "
        f"({_fmt(meta['latency']['images_per_sec'])} img/s)",
        "",
        "## Summary across splits",
        "",
        "| Split | N | Accuracy | Balanced Acc | Precision (w) | Recall (w) | F1 (w) | ROC-AUC | PR-AUC | MCC |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for split, m in report["splits"].items():
        lines.append(
            f"| {split} | {m['n_samples']} | {_fmt(m['accuracy'])} | {_fmt(m['balanced_accuracy'])} | "
            f"{_fmt(m['precision_weighted'])} | {_fmt(m['recall_weighted'])} | {_fmt(m['f1_weighted'])} | "
            f"{_fmt(m['roc_auc'])} | {_fmt(m['pr_auc'])} | {_fmt(m['mcc'])} |"
        )

    # Per-class tables.
    for split, m in report["splits"].items():
        lines += ["", f"### Per-class metrics — {split}", "",
                  "| Class | Support | Precision | Recall/Sensitivity | Specificity | F1 |",
                  "|---|---|---|---|---|---|"]
        for c in class_names:
            pc = m["per_class"][c]
            lines.append(
                f"| {c} | {m['class_support'][c]} | {_fmt(pc['precision'])} | "
                f"{_fmt(pc['recall_sensitivity'])} | {_fmt(pc['specificity'])} | {_fmt(pc['f1'])} |"
            )
        lines += ["", f"Confusion matrix (`{split}`): `{m['confusion_matrix']}`"]
    lines.append("")
    return "\n".join(lines)


def print_console_summary(report: Dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print("MODEL HEALTH REPORT")
    print("=" * 78)
    meta = report["meta"]
    print(f"Checkpoint : {meta['checkpoint']}")
    print(f"Params     : {meta['params_total']:,} total / {meta['params_trainable']:,} trainable")
    print(f"Latency    : {_fmt(meta['latency']['avg_ms_per_image'])} ms/image")
    print("-" * 78)
    header = f"{'split':<8}{'N':>6}{'acc':>9}{'bal_acc':>9}{'prec_w':>9}{'rec_w':>9}{'f1_w':>9}{'auc':>9}{'pr_auc':>9}"
    print(header)
    print("-" * 78)
    for split, m in report["splits"].items():
        print(
            f"{split:<8}{m['n_samples']:>6}{_fmt(m['accuracy']):>9}{_fmt(m['balanced_accuracy']):>9}"
            f"{_fmt(m['precision_weighted']):>9}{_fmt(m['recall_weighted']):>9}{_fmt(m['f1_weighted']):>9}"
            f"{_fmt(m['roc_auc']):>9}{_fmt(m['pr_auc']):>9}"
        )
    print("=" * 78 + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a full model health report.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--checkpoint", default=None,
                        help="Path to .pth (default: outputs/checkpoints/best_model.pth).")
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"],
                        choices=["train", "val", "test"],
                        help="Which splits to evaluate (skips any that are missing).")
    parser.add_argument("--output", default=None,
                        help="Output dir (default: <results_dir>/health).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg["project"]["seed"]))
    device = get_device(cfg["project"]["device"])
    class_names = list(cfg["data"]["class_names"])
    processed_dir = cfg["data"]["processed_dir"]

    checkpoint = args.checkpoint or os.path.join(
        cfg["output"]["checkpoint_dir"], cfg["output"]["best_model_name"]
    )
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}. Train a model first "
            f"(python train_pipeline.py) or pass --checkpoint."
        )

    out_dir = args.output or os.path.join(cfg["output"]["results_dir"], "health")
    os.makedirs(out_dir, exist_ok=True)

    # VLAD codebook (if used).
    codebook = None
    if cfg["classical_cv"]["sift_aggregation"].lower() == "vlad":
        cb_path = os.path.join(cfg["data"]["cache_dir"], "vlad_codebook.npy")
        if os.path.exists(cb_path):
            codebook = np.load(cb_path)
        else:
            print(f"[warn] VLAD codebook not found at {cb_path}; classical SIFT vectors will be zeros.")

    eval_tf = build_eval_transforms(cfg)
    bs = int(cfg["training"]["batch_size"])
    nw = int(cfg["data"]["num_workers"])

    # Discover available splits.
    available: Dict[str, CataractDataset] = {}
    for split in args.splits:
        sdir = os.path.join(processed_dir, split)
        if os.path.isdir(sdir) and len(_list_images(sdir, class_names)) > 0:
            available[split] = CataractDataset(sdir, cfg, eval_tf, vlad_codebook=codebook)
        else:
            print(f"[skip] split '{split}' has no images under {sdir}")
    if not available:
        raise RuntimeError("No evaluable splits found. Did you run the data split / training?")

    feature_dim = next(iter(available.values())).feature_dim
    model = build_model(cfg, feature_dim, device)
    ckpt = load_checkpoint(checkpoint, model, map_location=str(device))
    params = count_parameters(model)

    # Build report.
    report: Dict[str, Any] = {"meta": {}, "splits": {}}
    roc_curves: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for split, ds in available.items():
        loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw)
        y_true, y_pred, y_prob = _collect(model, loader, device)
        m = compute_split_metrics(y_true, y_pred, y_prob, class_names)
        report["splits"][split] = m
        roc_curves[split] = (y_true, y_prob)

        # Per-split plots.
        _plot_confusion(np.array(m["confusion_matrix"]), class_names,
                        os.path.join(out_dir, f"confusion_matrix_{split}.png"),
                        f"Confusion Matrix — {split}")
        if not np.isnan(m["roc_auc"]):
            _plot_roc(y_true, y_prob, m["roc_auc"],
                      os.path.join(out_dir, f"roc_curve_{split}.png"), f"ROC — {split}")
        if not np.isnan(m["pr_auc"]):
            _plot_pr(y_true, y_prob, m["pr_auc"],
                     os.path.join(out_dir, f"pr_curve_{split}.png"), f"Precision-Recall — {split}")

    _plot_roc_all(roc_curves, os.path.join(out_dir, "roc_all_splits.png"))

    # Model-level health (latency on the first available split).
    latency = _inference_latency(model, next(iter(available.values())), device)
    report["meta"] = {
        "checkpoint": checkpoint,
        "checkpoint_mb": os.path.getsize(checkpoint) / (1024 * 1024),
        "epoch": ckpt.get("epoch", "n/a"),
        "device": str(device),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "params_total": params["total"],
        "params_trainable": params["trainable"],
        "latency": latency,
        "class_names": class_names,
    }

    # Persist.
    json_path = os.path.join(out_dir, "health_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    md_path = os.path.join(out_dir, "health_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(render_markdown(report, class_names))

    print_console_summary(report)
    print(f"JSON report : {json_path}")
    print(f"Markdown    : {md_path}")
    print(f"Plots       : {out_dir}")


if __name__ == "__main__":
    main()
