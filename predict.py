"""
Inference on a single eye image (or a folder of images).

Pipeline:
    1. Binary model  -> Normal vs. Cataract  (uses the recall-tuned threshold)
    2. If Cataract   -> Severity model grades Mild / Moderate / Severe

Usage:
    python predict.py --image path/to/eye.jpg
    python predict.py --image path/to/folder/ --save-attention

Outputs the decision to the console and (optionally) an attention overlay PNG
showing where the network focused (the lens region).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from config import cfg, BINARY_CLASSES, SEVERITY_CLASSES, MODEL_DIR, FIGURE_DIR
from src.utils import get_device, load_checkpoint
from src.model import build_model
from src.classical_cv import extract_classical_features
from src.dataset import build_transforms

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _load_model(task, num_classes, device):
    path = MODEL_DIR / f"cataract_{task}_best.pt"
    if not path.exists():
        return None, {}
    model = build_model(cfg, num_classes=num_classes).to(device)
    ckpt = load_checkpoint(path, model, map_location=device)
    model.eval()
    return model, ckpt


def _prep(image_path):
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise RuntimeError(f"Cannot read image: {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (cfg.image_size, cfg.image_size))
    classical = extract_classical_features(rgb)
    tfm = build_transforms(train=False, image_size=cfg.image_size)
    img = tfm(rgb).unsqueeze(0)
    classical_t = torch.from_numpy(classical).float().unsqueeze(0)
    return rgb, img, classical_t


def _save_attention_overlay(rgb, att_map, save_path):
    att = att_map.squeeze().cpu().numpy()
    att = (att - att.min()) / (att.max() - att.min() + 1e-6)
    att = cv2.resize(att, (rgb.shape[1], rgb.shape[0]))
    heat = cv2.applyColorMap((att * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    overlay = (0.55 * rgb + 0.45 * heat).astype(np.uint8)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(save_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))


@torch.no_grad()
def predict_one(image_path, bin_model, bin_ckpt, sev_model, device, save_attention=False):
    rgb, img, classical = _prep(image_path)
    img, classical = img.to(device), classical.to(device)

    out = bin_model(img, classical)
    prob = F.softmax(out["logits"], dim=1).cpu().numpy()[0]
    threshold = bin_ckpt.get("decision_threshold", 0.5)
    cataract_prob = float(prob[1])
    is_cataract = cataract_prob >= threshold

    result = {
        "image": str(image_path),
        "cataract_probability": round(cataract_prob, 4),
        "decision_threshold": round(float(threshold), 3),
        "diagnosis": "Cataract" if is_cataract else "Normal",
    }

    if is_cataract and sev_model is not None:
        sev_out = sev_model(img, classical)
        sev_prob = F.softmax(sev_out["logits"], dim=1).cpu().numpy()[0]
        sev_idx = int(sev_prob.argmax())
        result["severity"] = SEVERITY_CLASSES[sev_idx]
        result["severity_confidence"] = round(float(sev_prob[sev_idx]), 4)
        result["severity_probabilities"] = {
            c: round(float(p), 4) for c, p in zip(SEVERITY_CLASSES, sev_prob)
        }
    elif is_cataract:
        result["severity"] = "unknown (severity model not trained)"

    if save_attention:
        out_png = FIGURE_DIR / f"attention_{Path(image_path).stem}.png"
        _save_attention_overlay(rgb, out["attention"], out_png)
        result["attention_overlay"] = str(out_png)

    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="Image file or folder")
    ap.add_argument("--save-attention", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    device = get_device("cpu" if args.cpu else cfg.device)

    bin_model, bin_ckpt = _load_model("binary", 2, device)
    if bin_model is None:
        raise SystemExit("Binary model not found. Train it: python train.py --task binary")
    sev_model, _ = _load_model("severity", len(SEVERITY_CLASSES), device)
    if sev_model is None:
        print("[note] severity model not found — only Normal/Cataract will be reported.")

    target = Path(args.image)
    paths = ([p for p in sorted(target.iterdir()) if p.suffix.lower() in IMG_EXTS]
             if target.is_dir() else [target])

    for p in paths:
        res = predict_one(p, bin_model, bin_ckpt, sev_model, device, args.save_attention)
        print("\n" + "-" * 50)
        for k, v in res.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
