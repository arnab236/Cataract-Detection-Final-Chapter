"""
Training entry point.

Usage (from the project root):

    # Binary cataract vs. normal
    python train.py --task binary --epochs 30 --batch-size 16

    # Cataract severity: mild / moderate / severe
    python train.py --task severity --epochs 30

The best model (by validation recall on the positive class for binary,
or macro-F1 for severity) is saved to outputs/models/.
The tuned decision threshold (binary) is saved alongside it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import cfg, BINARY_CLASSES, SEVERITY_CLASSES, BINARY_DATA_DIR, SEVERITY_DATA_DIR, MODEL_DIR
from src.utils import set_seed, get_device, save_checkpoint, count_parameters
from src.dataset import build_dataloaders
from src.model import build_model
from src.losses import build_classification_loss
from src.engine import run_epoch
from src.metrics import compute_metrics, tune_threshold_for_recall, pretty_print


def parse_args():
    ap = argparse.ArgumentParser(description="Train the Cataract Detection model")
    ap.add_argument("--task", choices=["binary", "severity"], default="binary")
    ap.add_argument("--epochs", type=int, default=cfg.num_epochs)
    ap.add_argument("--batch-size", type=int, default=cfg.batch_size)
    ap.add_argument("--lr", type=float, default=cfg.lr)
    ap.add_argument("--num-workers", type=int, default=cfg.num_workers)
    ap.add_argument("--no-pretrained", action="store_true",
                    help="Disable ImageNet-pretrained backbones (faster smoke test)")
    ap.add_argument("--cpu", action="store_true", help="Force CPU")
    return ap.parse_args()


def main():
    args = parse_args()
    set_seed(cfg.seed)

    if args.no_pretrained:
        cfg.pretrained_backbone = False
    device = get_device("cpu" if args.cpu else cfg.device)
    print(f"Device: {device}")

    if args.task == "binary":
        data_dir = BINARY_DATA_DIR
        class_names = BINARY_CLASSES
        num_classes = 2
    else:
        data_dir = SEVERITY_DATA_DIR
        class_names = SEVERITY_CLASSES
        num_classes = len(SEVERITY_CLASSES)

    loaders = build_dataloaders(
        data_dir, class_names, args.batch_size, args.num_workers, balance=True
    )
    if "train" not in loaders:
        raise SystemExit(f"No training data found under {data_dir/'train'}. "
                         f"See data/README.md or run scripts/make_dummy_data.py")

    model = build_model(cfg, num_classes=num_classes).to(device)
    print(f"Trainable parameters: {count_parameters(model):,}")

    loss_fn = build_classification_loss(cfg, num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_score = -1.0
    best_path = MODEL_DIR / f"cataract_{args.task}_best.pt"
    history = []

    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, loaders["train"], loss_fn, optimizer, device, cfg,
                       train=True, use_gain_mining=True)
        scheduler.step()

        log = {"epoch": epoch, "train_loss": tr["loss"]}

        if "val" in loaders:
            va = run_epoch(model, loaders["val"], loss_fn, optimizer, device, cfg,
                           train=False)
            pos_prob = va["y_prob"][:, 1] if num_classes == 2 else None
            m = compute_metrics(va["y_true"], va["y_pred"], pos_prob,
                                class_names, positive_index=1)
            log.update({"val_loss": va["loss"], "val_acc": m["accuracy"],
                        "val_f1": m["f1_macro"]})

            # selection metric: recall on cataract for binary, macro-F1 for severity
            if num_classes == 2:
                score = m.get("sensitivity_recall_positive", 0.0)
                log["val_recall_cataract"] = score
            else:
                score = m["f1_macro"]

            print(f"[{epoch:03d}] train_loss={tr['loss']:.4f} "
                  f"val_loss={va['loss']:.4f} val_acc={m['accuracy']:.4f} "
                  f"val_f1={m['f1_macro']:.4f} select={score:.4f}")

            if score > best_score:
                best_score = score
                extra = {"class_names": class_names, "task": args.task,
                         "num_classes": num_classes}
                if num_classes == 2 and pos_prob is not None:
                    thr, rec = tune_threshold_for_recall(
                        va["y_true"], pos_prob, cfg.target_recall)
                    extra["decision_threshold"] = thr
                    extra["threshold_recall"] = rec
                    print(f"      -> new best. tuned threshold={thr:.3f} "
                          f"(recall {rec:.3f})")
                save_checkpoint(best_path, model, optimizer, extra)
        else:
            print(f"[{epoch:03d}] train_loss={tr['loss']:.4f} (no val split)")
            save_checkpoint(best_path, model, optimizer,
                            {"class_names": class_names, "task": args.task,
                             "num_classes": num_classes})

        history.append(log)

    with open(MODEL_DIR / f"history_{args.task}.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"\nDone. Best model -> {best_path}")


if __name__ == "__main__":
    main()
