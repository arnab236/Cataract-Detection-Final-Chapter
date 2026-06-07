"""Visualization utilities: Grad-CAM on the GAIN fusion layer, GAIN attention
maps, and prediction overlays — all aimed at confirming the model attends to
the lens region.
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class GradCAM:
    """Grad-CAM for the GAIN 1x1 convolutional fusion layer.

    Hooks the fusion module to capture forward activations and backward
    gradients, then produces a class-discriminative localization heatmap.
    """

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None):
        self.model = model
        # Default target: the GAIN fusion stage (where attention is computed).
        self.target_layer = target_layer if target_layer is not None else model.gain.fusion
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._handles = []
        self._register()

    def _register(self) -> None:
        def fwd_hook(_module, _inp, out):
            self.activations = out.detach()

        def bwd_hook(_module, _grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self._handles.append(self.target_layer.register_forward_hook(fwd_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(bwd_hook))

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def __call__(
        self,
        image: torch.Tensor,
        classical: torch.Tensor,
        class_idx: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, float]:
        """Compute a normalized CAM (H, W) in [0,1] for one sample.

        ``image`` and ``classical`` must include the batch dim (B=1).
        Returns (cam, predicted_class, confidence).
        """
        self.model.eval()
        self.model.zero_grad()

        logits = self.model(image, classical)
        probs = torch.softmax(logits, dim=1)
        if class_idx is None:
            class_idx = int(probs.argmax(dim=1).item())
        confidence = float(probs[0, class_idx].item())

        score = logits[0, class_idx]
        score.backward(retain_graph=False)

        # Weight activations by global-average-pooled gradients.
        grads = self.gradients              # (1, C, h, w)
        acts = self.activations             # (1, C, h, w)
        weights = grads.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * acts).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)

        cam = F.interpolate(
            cam, size=image.shape[-2:], mode="bilinear", align_corners=False
        )
        cam = cam.squeeze().cpu().numpy()
        cam -= cam.min()
        denom = cam.max() + 1e-8
        cam /= denom
        return cam, class_idx, confidence


def _denormalize(img_tensor: torch.Tensor, mean: List[float], std: List[float]) -> np.ndarray:
    """Convert a normalized (3,H,W) tensor back to an RGB uint8 image."""
    img = img_tensor.detach().cpu().numpy().transpose(1, 2, 0)
    img = img * np.array(std) + np.array(mean)
    img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    return img


def overlay_heatmap(rgb_image: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Overlay a [0,1] heatmap on an RGB uint8 image."""
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(rgb_image, 1 - alpha, heatmap, alpha, 0)
    return overlay


def save_gradcam_visualization(
    model: nn.Module,
    image: torch.Tensor,
    classical: torch.Tensor,
    mean: List[float],
    std: List[float],
    class_names: List[str],
    save_path: str,
    class_idx: Optional[int] = None,
) -> None:
    """Run Grad-CAM + GAIN attention for a single sample and save a 3-panel figure."""
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

    cam_engine = GradCAM(model)
    cam, pred_idx, conf = cam_engine(image, classical, class_idx=class_idx)

    # GAIN attention map (captured during the forward pass above).
    attn = model.gain.last_attention
    if attn is not None:
        attn_map = F.interpolate(
            attn, size=image.shape[-2:], mode="bilinear", align_corners=False
        )
        attn_map = attn_map.squeeze().detach().cpu().numpy()
        attn_map -= attn_map.min()
        attn_map /= attn_map.max() + 1e-8
    else:
        attn_map = np.zeros(image.shape[-2:])

    cam_engine.remove()

    rgb = _denormalize(image[0], mean, std)
    cam_overlay = overlay_heatmap(rgb, cam)
    attn_overlay = overlay_heatmap(rgb, attn_map)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    axes[0].imshow(rgb)
    axes[0].set_title("Input (CLAHE)")
    axes[1].imshow(cam_overlay)
    axes[1].set_title(f"Grad-CAM: {class_names[pred_idx]} ({conf:.2f})")
    axes[2].imshow(attn_overlay)
    axes[2].set_title("GAIN Attention (lens region)")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_training_history(history: List[dict], save_path: str) -> None:
    """Plot train loss + val accuracy/AUC across epochs."""
    if not history:
        return
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_acc = [h["accuracy"] for h in history]
    val_auc = [h.get("roc_auc", float("nan")) for h in history]

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(epochs, train_loss, "r-", label="train_loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss", color="r")
    ax1.tick_params(axis="y", labelcolor="r")

    ax2 = ax1.twinx()
    ax2.plot(epochs, val_acc, "b-", label="val_acc")
    ax2.plot(epochs, val_auc, "g--", label="val_auc")
    ax2.set_ylabel("Metric", color="b")
    ax2.tick_params(axis="y", labelcolor="b")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")
    plt.title("Training History")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
