"""Training loop with validation, LR scheduling, early stopping and best-model
checkpointing.

The :class:`Trainer` is framework-agnostic about *how* data is prepared — it
receives ready-made dataloaders. ``train_pipeline.py`` is responsible for
building the datasets/loaders and invoking the trainer.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..utils.helpers import save_checkpoint
from .evaluate import evaluate_model
from .losses import build_loss


class EarlyStopping:
    """Stop training when a monitored metric stops improving."""

    def __init__(self, mode: str = "max", patience: int = 8, min_delta: float = 0.0):
        assert mode in ("min", "max")
        self.mode = mode
        self.patience = patience
        self.min_delta = min_delta
        self.best: Optional[float] = None
        self.counter = 0
        self.should_stop = False

    def _improved(self, current: float) -> bool:
        if self.best is None:
            return True
        if self.mode == "max":
            return current > self.best + self.min_delta
        return current < self.best - self.min_delta

    def step(self, current: float) -> bool:
        """Return True if this is a new best."""
        if self._improved(current):
            self.best = current
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        cfg: Dict[str, Any],
        device: torch.device,
        train_loader: DataLoader,
        val_loader: DataLoader,
        logger: logging.Logger,
    ):
        self.model = model
        self.cfg = cfg
        self.device = device
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.logger = logger

        tcfg = cfg["training"]
        self.epochs = int(tcfg["epochs"])
        self.criterion = build_loss(cfg)

        self.optimizer = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=float(tcfg["learning_rate"]),
            weight_decay=float(tcfg["weight_decay"]),
        )

        scfg = tcfg["scheduler"]
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=int(scfg.get("t_max", self.epochs)),
            eta_min=float(scfg.get("eta_min", 1e-6)),
        )

        escfg = tcfg["early_stopping"]
        self.es_enabled = bool(escfg.get("enabled", True))
        self.monitor = str(escfg.get("monitor", "val_auc"))
        self.es = EarlyStopping(
            mode=str(escfg.get("mode", "max")),
            patience=int(escfg.get("patience", 8)),
            min_delta=float(escfg.get("min_delta", 0.0)),
        )

        ocfg = cfg["output"]
        self.ckpt_dir = ocfg["checkpoint_dir"]
        self.best_path = os.path.join(self.ckpt_dir, ocfg["best_model_name"])
        self.last_path = os.path.join(self.ckpt_dir, ocfg["last_model_name"])
        os.makedirs(self.ckpt_dir, exist_ok=True)

        self.class_names = list(cfg["data"]["class_names"])
        self.history: List[Dict[str, Any]] = []

    # ---- one epoch -----------------------------------------------------
    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        running = 0.0
        n = 0
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.epochs} [train]", leave=False)
        for images, classical, labels in pbar:
            images = images.to(self.device, non_blocking=True)
            classical = classical.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()
            logits = self.model(images, classical)
            loss = self.criterion(logits, labels)
            loss.backward()
            self.optimizer.step()

            bs = labels.size(0)
            running += loss.item() * bs
            n += bs
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        return running / max(n, 1)

    # ---- fit -----------------------------------------------------------
    def fit(self) -> Dict[str, Any]:
        monitor_key = self.monitor.replace("val_", "")
        self.logger.info(
            f"Starting training for {self.epochs} epochs | monitor={self.monitor} "
            f"({self.es.mode}) | device={self.device}"
        )

        best_metric = float("-inf") if self.es.mode == "max" else float("inf")

        for epoch in range(1, self.epochs + 1):
            train_loss = self._train_epoch(epoch)

            val_metrics = evaluate_model(
                self.model,
                self.val_loader,
                self.device,
                class_names=self.class_names,
                save_plots=False,
            )
            current_lr = self.optimizer.param_groups[0]["lr"]
            self.scheduler.step()

            # Resolve monitored value.
            if monitor_key == "loss":
                monitored = val_metrics.get("loss", train_loss)
            elif monitor_key == "acc":
                monitored = val_metrics["accuracy"]
            elif monitor_key == "auc":
                monitored = val_metrics["roc_auc"]
                if monitored != monitored:  # NaN guard
                    monitored = val_metrics["f1"]
            else:
                monitored = val_metrics.get(monitor_key, val_metrics["accuracy"])

            self.logger.info(
                f"Epoch {epoch:03d} | lr {current_lr:.2e} | train_loss {train_loss:.4f} | "
                f"val_acc {val_metrics['accuracy']:.4f} | val_f1 {val_metrics['f1']:.4f} | "
                f"val_auc {val_metrics['roc_auc']:.4f} | val_prec {val_metrics['precision']:.4f} | "
                f"val_rec {val_metrics['recall']:.4f}"
            )
            self.history.append(
                {"epoch": epoch, "train_loss": train_loss, "lr": current_lr, **val_metrics}
            )

            # Best checkpoint + early stopping.
            is_best = self.es.step(monitored)
            if is_best:
                best_metric = monitored
                save_checkpoint(
                    self.best_path,
                    self.model,
                    self.optimizer,
                    self.scheduler,
                    epoch=epoch,
                    best_metric=best_metric,
                    extra={"monitor": self.monitor, "metrics": val_metrics},
                )
                self.logger.info(
                    f"  -> New best ({self.monitor}={best_metric:.4f}); saved to {self.best_path}"
                )

            # Always keep the latest.
            save_checkpoint(
                self.last_path,
                self.model,
                self.optimizer,
                self.scheduler,
                epoch=epoch,
                best_metric=best_metric,
            )

            if self.es_enabled and self.es.should_stop:
                self.logger.info(
                    f"Early stopping at epoch {epoch} (no improvement for "
                    f"{self.es.patience} epochs). Best {self.monitor}={best_metric:.4f}"
                )
                break

        return {"best_metric": best_metric, "history": self.history, "best_path": self.best_path}
