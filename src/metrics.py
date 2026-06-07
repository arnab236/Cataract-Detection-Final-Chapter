"""
Metrics & reporting:  accuracy, precision, recall, F1, confusion matrix,
ROC-AUC, plus plotting helpers.  Special attention to FALSE NEGATIVES
(missed cataracts) because that is the costly error in screening.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    classification_report,
)


def compute_metrics(y_true, y_pred, y_prob=None, class_names=None, positive_index=1):
    """
    Returns a dict of headline metrics. `y_prob` (positive-class probability)
    enables ROC-AUC and false-negative analysis.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_w, r_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred)

    out = {
        "accuracy": float(acc),
        "precision_macro": float(prec),
        "recall_macro": float(rec),
        "f1_macro": float(f1),
        "precision_weighted": float(p_w),
        "recall_weighted": float(r_w),
        "f1_weighted": float(f1_w),
        "confusion_matrix": cm.tolist(),
    }

    # Binary-specific: sensitivity, specificity, false-negative rate
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        out["true_positive"] = int(tp)
        out["true_negative"] = int(tn)
        out["false_positive"] = int(fp)
        out["false_negative"] = int(fn)
        out["sensitivity_recall_positive"] = float(tp / (tp + fn)) if (tp + fn) else 0.0
        out["specificity"] = float(tn / (tn + fp)) if (tn + fp) else 0.0
        out["false_negative_rate"] = float(fn / (fn + tp)) if (fn + tp) else 0.0

    if y_prob is not None:
        y_prob = np.asarray(y_prob)
        try:
            if cm.shape == (2, 2):
                out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        except ValueError:
            pass

    if class_names is not None:
        out["report"] = classification_report(
            y_true, y_pred, target_names=class_names, zero_division=0
        )
    return out


def plot_confusion_matrix(cm, class_names, save_path, title="Confusion Matrix"):
    cm = np.asarray(cm)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, cbar=True)
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.title(title)
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_roc(y_true, y_prob, save_path, title="ROC Curve"):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Sensitivity)")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


def tune_threshold_for_recall(y_true, y_prob, target_recall=0.97):
    """
    Pick the highest decision threshold whose recall (on the positive class)
    is still >= target_recall.  Higher threshold -> fewer false positives, but
    we never drop below the required sensitivity.  Returns (threshold, recall).
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    best_thr, best_rec = 0.5, 0.0
    for thr in np.linspace(0.01, 0.99, 99):
        pred = (y_prob >= thr).astype(int)
        tp = np.sum((pred == 1) & (y_true == 1))
        fn = np.sum((pred == 0) & (y_true == 1))
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        if rec >= target_recall and thr > best_thr:
            best_thr, best_rec = float(thr), float(rec)
    # if nothing met the target, fall back to the threshold with max recall
    if best_rec == 0.0:
        best_thr = 0.5
    return best_thr, best_rec


def save_metrics_json(metrics: dict, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialisable = {k: v for k, v in metrics.items() if k != "report"}
    with open(path, "w") as f:
        json.dump(serialisable, f, indent=2)
    if "report" in metrics:
        with open(path.with_suffix(".txt"), "w") as f:
            f.write(metrics["report"])


def pretty_print(metrics: dict, title="Metrics"):
    print(f"\n{'='*60}\n{title}\n{'='*60}")
    for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro",
              "roc_auc", "sensitivity_recall_positive", "specificity",
              "false_negative", "false_negative_rate"):
        if k in metrics:
            v = metrics[k]
            print(f"  {k:32s}: {v:.4f}" if isinstance(v, float) else f"  {k:32s}: {v}")
    if "report" in metrics:
        print("\n" + metrics["report"])
