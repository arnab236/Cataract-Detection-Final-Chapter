"""
Training script for MS-GAIN cataract detection.

Usage
-----
  python src/train.py                  # uses defaults in config.py
  python src/train.py --epochs 80 --lr 1e-4
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import f1_score, recall_score

# Make sure src/ is on the path when running directly
sys.path.insert(0, str(Path(__file__).parent))

from config import Config
from dataset import build_loader, GLCM_DIM
from losses import CombinedLoss
from model import MSGAIN


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(cfg: Config) -> torch.device:
    if cfg.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(cfg.device)


# ─────────────────────────────────────────────────────────────────────────────
# One epoch
# ─────────────────────────────────────────────────────────────────────────────

def _metrics(preds, labels):
    preds  = np.array(preds)
    labels = np.array(labels)
    acc    = (preds == labels).mean()
    f1     = f1_score(labels, preds, average="macro", zero_division=0)
    # Sensitivity: did we catch any cataract?
    c_pred = (preds  > 0).astype(int)
    c_true = (labels > 0).astype(int)
    sens   = recall_score(c_true, c_pred, zero_division=0)
    return acc, f1, sens


def train_epoch(model, loader, optimizer, criterion, device, scaler):
    model.train()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for imgs, glcm, labels in loader:
        imgs   = imgs.to(device, non_blocking=True)
        glcm   = glcm.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits = model(imgs, glcm)
                loss, _, _ = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(imgs, glcm)
            loss, _, _ = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        total_loss += loss.item()
        all_preds.extend(logits.argmax(1).cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    acc, f1, sens = _metrics(all_preds, all_labels)
    return total_loss / len(loader), acc, f1, sens


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for imgs, glcm, labels in loader:
        imgs   = imgs.to(device, non_blocking=True)
        glcm   = glcm.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(imgs, glcm)
        loss, _, _ = criterion(logits, labels)
        total_loss += loss.item()
        all_preds.extend(logits.argmax(1).cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    acc, f1, sens = _metrics(all_preds, all_labels)
    return total_loss / len(loader), acc, f1, sens


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(cfg: Config):
    seed_everything(cfg.seed)
    device = get_device(cfg)
    print(f"\nDevice: {device}")

    Path(cfg.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.results_dir).mkdir(parents=True, exist_ok=True)

    # ── Data ──────────────────────────────────────────────────────────────
    train_loader = build_loader(cfg.data_dir, "train", cfg.batch_size,
                                cfg.img_size, cfg.num_workers, balanced=True)
    val_loader   = build_loader(cfg.data_dir, "val",   cfg.batch_size,
                                cfg.img_size, cfg.num_workers, balanced=False)

    # ── Model ─────────────────────────────────────────────────────────────
    model = MSGAIN(
        num_classes  = cfg.num_classes,
        glcm_dim     = GLCM_DIM,
        branch_ch    = cfg.branch_channels,
        hidden_ch    = cfg.hidden_channels,
        dropout      = cfg.dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}\n")

    # ── Loss ──────────────────────────────────────────────────────────────
    cw = torch.tensor(cfg.class_weights, dtype=torch.float32)
    criterion = CombinedLoss(
        class_weights  = cw,
        gamma          = cfg.focal_gamma,
        label_smoothing= cfg.label_smoothing,
        lam_fn         = cfg.lambda_fn,
    )

    # ── Optimiser + Scheduler ─────────────────────────────────────────────
    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max    = cfg.num_epochs - cfg.warmup_epochs,
        eta_min  = cfg.min_lr,
    )

    # Linear warm-up
    def warmup_fn(ep):
        if ep < cfg.warmup_epochs:
            return (ep + 1) / cfg.warmup_epochs
        return 1.0

    warmup_sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=warmup_fn)

    # AMP scaler
    use_amp = cfg.mixed_precision and device.type == "cuda"
    scaler  = torch.cuda.amp.GradScaler() if use_amp else None

    # ── Training loop ─────────────────────────────────────────────────────
    best_metric   = 0.0          # 0.4·acc + 0.6·sensitivity
    patience_cnt  = 0
    history       = []

    print(f"{'Ep':>4}  {'TLoss':>7}  {'TAcc':>6}  {'TF1':>6}  {'TSens':>6}  "
          f"{'VLoss':>7}  {'VAcc':>6}  {'VF1':>6}  {'VSens':>6}  {'LR':>9}  {'Time':>6}")
    print("-" * 110)

    for epoch in range(1, cfg.num_epochs + 1):
        t0 = time.time()

        tr_loss, tr_acc, tr_f1, tr_sens = train_epoch(
            model, train_loader, optimizer, criterion, device, scaler
        )
        vl_loss, vl_acc, vl_f1, vl_sens = eval_epoch(
            model, val_loader, criterion, device
        )

        # Step schedulers
        if epoch <= cfg.warmup_epochs:
            warmup_sched.step()
        else:
            scheduler.step()

        lr_now = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        metric = 0.4 * vl_acc + 0.6 * vl_sens   # emphasise sensitivity

        print(
            f"{epoch:4d}  {tr_loss:7.4f}  {tr_acc:6.4f}  {tr_f1:6.4f}  {tr_sens:6.4f}  "
            f"{vl_loss:7.4f}  {vl_acc:6.4f}  {vl_f1:6.4f}  {vl_sens:6.4f}  "
            f"{lr_now:9.2e}  {elapsed:5.1f}s"
            + ("  ✓" if metric > best_metric else "")
        )

        row = dict(
            epoch=epoch,
            train_loss=tr_loss, train_acc=tr_acc, train_f1=tr_f1, train_sens=tr_sens,
            val_loss=vl_loss,   val_acc=vl_acc,   val_f1=vl_f1,   val_sens=vl_sens,
            lr=lr_now,
        )
        history.append(row)

        if metric > best_metric:
            best_metric  = metric
            patience_cnt = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_acc": vl_acc,
                    "val_f1":  vl_f1,
                    "val_sens": vl_sens,
                    "best_metric": best_metric,
                    "config": cfg.__dict__,
                },
                Path(cfg.checkpoint_dir) / "best_model.pth",
            )
        else:
            patience_cnt += 1
            if patience_cnt >= cfg.patience:
                print(f"\nEarly stopping at epoch {epoch}.")
                break

    # Save last checkpoint
    torch.save(
        {"epoch": epoch, "model_state_dict": model.state_dict()},
        Path(cfg.checkpoint_dir) / "last_model.pth",
    )

    with open(Path(cfg.results_dir) / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nBest combined metric (0.4·acc + 0.6·sens): {best_metric:.4f}")
    print(f"Checkpoints saved to: {cfg.checkpoint_dir}/")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",    default=None)
    p.add_argument("--epochs",      type=int,   default=None)
    p.add_argument("--batch_size",  type=int,   default=None)
    p.add_argument("--lr",          type=float, default=None)
    p.add_argument("--device",      default=None)
    p.add_argument("--num_workers", type=int,   default=None)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg  = Config()
    if args.data_dir:    cfg.data_dir    = args.data_dir
    if args.epochs:      cfg.num_epochs  = args.epochs
    if args.batch_size:  cfg.batch_size  = args.batch_size
    if args.lr:          cfg.lr          = args.lr
    if args.device:      cfg.device      = args.device
    if args.num_workers is not None: cfg.num_workers = args.num_workers
    main(cfg)
