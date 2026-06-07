"""
Plot training curves from the saved history JSON.

Usage
-----
  python src/plot_training.py
  python src/plot_training.py --history results/training_history.json
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--history", default="results/training_history.json")
    p.add_argument("--out",     default="results/training_curves.png")
    args = p.parse_args()

    hist_path = Path(args.history)
    if not hist_path.exists():
        print(f"History file not found: {hist_path}")
        sys.exit(1)

    with open(hist_path) as f:
        history = json.load(f)

    epochs     = [h["epoch"]      for h in history]
    tr_loss    = [h["train_loss"] for h in history]
    vl_loss    = [h["val_loss"]   for h in history]
    tr_acc     = [h["train_acc"]  for h in history]
    vl_acc     = [h["val_acc"]    for h in history]
    tr_f1      = [h["train_f1"]   for h in history]
    vl_f1      = [h["val_f1"]     for h in history]
    tr_sens    = [h["train_sens"] for h in history]
    vl_sens    = [h["val_sens"]   for h in history]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("MS-GAIN Training Curves", fontsize=14, fontweight="bold")

    def _plot(ax, tr, vl, title, ylabel):
        ax.plot(epochs, tr, label="Train", lw=2, color="#378ADD")
        ax.plot(epochs, vl, label="Val",   lw=2, color="#D85A30")
        ax.set_title(title); ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
        ax.legend(); ax.grid(True, alpha=0.3)

    _plot(axes[0, 0], tr_loss, vl_loss, "Loss",        "Loss")
    _plot(axes[0, 1], tr_acc,  vl_acc,  "Accuracy",    "Accuracy")
    _plot(axes[1, 0], tr_f1,   vl_f1,   "Macro F1",    "F1")
    _plot(axes[1, 1], tr_sens, vl_sens, "Sensitivity\n(Cataract detection recall)", "Sensitivity")

    plt.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Training curves saved to: {out_path}")


if __name__ == "__main__":
    main()
