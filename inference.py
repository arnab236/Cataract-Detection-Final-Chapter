"""Single-image inference.

Usage:
    python inference.py --image path/to/fundus.jpg \
        --checkpoint outputs/checkpoints/best_model.pth \
        --config configs/config.yaml [--gradcam out.png]

Prints the predicted class (``Cataract`` or ``Normal``) and confidence score.
"""

from __future__ import annotations

import argparse
import os

import cv2
import numpy as np
import torch

from src.data.preprocessing import build_eval_transforms
from src.models.classical_cv import ClassicalCVExtractor
from src.models.classifier import build_model
from src.utils.helpers import get_device, load_checkpoint, load_config
from src.utils.visualize import save_gradcam_visualization


def load_image_rgb(path: str) -> np.ndarray:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cataract vs Normal — single image inference.")
    parser.add_argument("--image", required=True, help="Path to the fundus image.")
    parser.add_argument("--checkpoint", default="outputs/checkpoints/best_model.pth")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--gradcam", default=None, help="Optional path to save a Grad-CAM figure.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg["project"]["device"])
    class_names = list(cfg["data"]["class_names"])
    image_size = int(cfg["data"]["image_size"])

    # Load VLAD codebook if used.
    codebook = None
    if cfg["classical_cv"]["sift_aggregation"].lower() == "vlad":
        cb_path = os.path.join(cfg["data"]["cache_dir"], "vlad_codebook.npy")
        if os.path.exists(cb_path):
            codebook = np.load(cb_path)

    # Extract classical features from the raw (resized) image.
    rgb = load_image_rgb(args.image)
    rgb_resized = cv2.resize(rgb, (image_size, image_size))
    extractor = ClassicalCVExtractor(cfg, vlad_codebook=codebook)
    classical_vec = extractor.extract(rgb_resized).astype(np.float32)
    classical = torch.from_numpy(classical_vec).unsqueeze(0).to(device)

    # Deep-stream preprocessing.
    transform = build_eval_transforms(cfg)
    image = transform(image=rgb)["image"].float().unsqueeze(0).to(device)

    # Build model + load weights.
    model = build_model(cfg, extractor.feature_dim, device)
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    load_checkpoint(args.checkpoint, model, map_location=str(device))
    model.eval()

    with torch.no_grad():
        logits = model(image, classical)
        probs = torch.softmax(logits, dim=1)[0]
    pred_idx = int(probs.argmax().item())
    confidence = float(probs[pred_idx].item())
    label = class_names[pred_idx].capitalize()

    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.4f}")
    print(
        "Class probabilities: "
        + ", ".join(f"{class_names[i].capitalize()}={probs[i].item():.4f}" for i in range(len(class_names)))
    )

    if args.gradcam:
        aug = cfg["augmentation"]
        save_gradcam_visualization(
            model,
            image,
            classical,
            mean=aug["mean"],
            std=aug["std"],
            class_names=class_names,
            save_path=args.gradcam,
            class_idx=pred_idx,
        )
        print(f"Grad-CAM saved to: {args.gradcam}")


if __name__ == "__main__":
    main()
