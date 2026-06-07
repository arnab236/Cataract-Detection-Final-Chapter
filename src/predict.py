"""
Single-image or folder prediction with MS-GAIN.

Usage
-----
  python src/predict.py --input eye.jpg
  python src/predict.py --input folder_of_images/
  python src/predict.py --input eye.jpg --ckpt checkpoints/best_model.pth
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from config import Config
from dataset import compute_glcm, GLCM_DIM
from model import MSGAIN

CLASS_NAMES = ["normal", "mild cataract", "moderate cataract", "severe cataract"]
_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_model(ckpt_path: str, cfg: Config, device: torch.device) -> MSGAIN:
    model = MSGAIN(
        num_classes = cfg.num_classes,
        glcm_dim    = GLCM_DIM,
        branch_ch   = cfg.branch_channels,
        hidden_ch   = cfg.hidden_channels,
        dropout     = 0.0,
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict_image(model, img_path: str, device: torch.device) -> dict:
    img = Image.open(img_path).convert("RGB")
    img_224 = transforms.Resize((224, 224))(img)

    glcm = torch.from_numpy(compute_glcm(img_224)).unsqueeze(0).to(device)
    img_t = _TRANSFORM(img).unsqueeze(0).to(device)

    logits = model(img_t, glcm)
    probs  = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    pred   = int(probs.argmax())

    return {
        "file":        str(img_path),
        "prediction":  CLASS_NAMES[pred],
        "class_idx":   pred,
        "confidence":  float(probs[pred]),
        "probabilities": {cls: float(p) for cls, p in zip(CLASS_NAMES, probs)},
    }


def print_result(r: dict):
    bar = "█" * int(r["confidence"] * 30)
    print(f"\n  File       : {r['file']}")
    print(f"  Prediction : {r['prediction'].upper()}")
    print(f"  Confidence : {r['confidence']:.1%}  {bar}")
    print("  Probabilities:")
    for cls, p in r["probabilities"].items():
        blen = int(p * 20)
        print(f"    {cls:>18} : {p:5.1%}  {'█' * blen}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input",  required=True, help="Image file or folder")
    p.add_argument("--ckpt",   default="checkpoints/best_model.pth")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
             if args.device == "auto" else torch.device(args.device)

    cfg   = Config()
    model = load_model(args.ckpt, cfg, device)

    input_path = Path(args.input)
    if input_path.is_file():
        paths = [input_path]
    elif input_path.is_dir():
        paths = [p for p in input_path.iterdir() if p.suffix.lower() in _EXTS]
        print(f"Found {len(paths)} image(s) in {input_path}")
    else:
        print(f"Error: {args.input} is not a file or directory.")
        sys.exit(1)

    for img_path in sorted(paths):
        try:
            result = predict_image(model, img_path, device)
            print_result(result)
        except Exception as e:
            print(f"  [ERROR] {img_path}: {e}")


if __name__ == "__main__":
    main()
