# Cataract vs Normal — Fundus Image Classification

A production-ready PyTorch project that classifies fundus images as **Cataract**
or **Normal** using a custom hybrid architecture that fuses deep multi-scale
features, a CNN+Transformer backbone, and classical computer-vision texture/keypoint
features through a Guided Attention Inference Network (GAIN).

---

## Architecture

```
                    ┌──────────────────────────────────────────────────────────┐
Input 224×224×3 ───►│ Stream 1: Multi-Scale Feature Extraction                  │
                    │   ├─ 3×3 Conv → BN → ReLU ┐                                │
                    │   ├─ 5×5 Conv → BN → ReLU ├─ concat ─► 1×1 proj → 3 ch     │
                    │   └─ 7×7 Conv → BN → ReLU ┘                                │
                    └───────────────────────────┬──────────────────────────────┘
                                                 ▼
                    ┌──────────────────────────────────────────────────────────┐
                    │ Hybrid Backbone                                           │
                    │   MobileNetV3-Small (local CNN)  ┐                         │
                    │   Swin-Tiny Transformer (global) ├─ merge (concat|add)    │
                    │                                  ┘  → feature map (B,C,7,7)│
                    └───────────────────────────┬──────────────────────────────┘
                                                 │
Input 224×224×3 ──► Stream 2: Classical CV       │
   SIFT descriptors → VLAD/mean  ┐               │
   GLCM (5 Haralick props)       ├─ vector ─► FC projector ─► (B,Cp,7,7)
                                 ┘               │            │
                                                 ▼            ▼
                    ┌──────────────────────────────────────────────────────────┐
                    │ GAIN — Guided Attention Inference Network                 │
                    │   concat(backbone, classical) ─► 1×1 Conv Fusion          │
                    │   ─► spatial attention (lens region) ─► × ─► GAP          │
                    └───────────────────────────┬──────────────────────────────┘
                                                 ▼
                              FC + Softmax  ─►  Cataract vs Normal
```

### Component summary

| Stage | Module | Implementation |
|-------|--------|----------------|
| Multi-scale | `src/models/multi_scale.py` | Parallel 3×3 / 5×5 / 7×7 conv → BN → ReLU, concat, 1×1 projection to 3 channels |
| Classical CV | `src/models/classical_cv.py` | OpenCV SIFT (VLAD/mean aggregation) + skimage GLCM (5 Haralick props) → fixed vector; FC projector → spatial map |
| Backbone | `src/models/backbone.py` | `torchvision.mobilenet_v3_small` features + `timm` `swin_tiny_patch4_window7_224`, merged |
| GAIN | `src/models/gain.py` | 1×1 conv fusion of backbone + classical features, sigmoid attention map, Global Average Pooling |
| Head | `src/models/classifier.py` | Dropout + Linear + Softmax (binary) |

The classical SIFT/GLCM features are **precomputed on CPU (numpy) inside the
`Dataset`** and returned as a tensor alongside each image, then injected at the
GAIN stage during the forward pass. Batch dimensions are handled correctly
throughout.

---

## Project structure

```
cataract_detection/
├── data/
│   ├── raw/{cataract,normal}/        # put your original images here
│   └── processed/{train,val,test}/   # auto-created by the stratified split
├── src/
│   ├── data/         dataset.py, preprocessing.py
│   ├── models/       multi_scale.py, classical_cv.py, backbone.py, gain.py, classifier.py
│   ├── training/     train.py, evaluate.py, losses.py
│   └── utils/        logger.py, visualize.py, helpers.py
├── configs/config.yaml
├── notebooks/exploration.ipynb
├── outputs/{checkpoints,logs,results}/
├── inference.py
├── train_pipeline.py
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# 1. (Recommended) create a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

> **SIFT note:** SIFT lives in `opencv-contrib-python` (already pinned in
> `requirements.txt`). Do not also install plain `opencv-python`, or the two
> can shadow each other.

### Data

Place your images under:

```
data/raw/cataract/*.jpg
data/raw/normal/*.jpg
```

The training pipeline performs a **stratified** train/val/test split
(ratios in `configs/config.yaml`) and copies images into `data/processed/`.

---

## Training

```bash
python train_pipeline.py --config configs/config.yaml
# force a fresh data split:
python train_pipeline.py --config configs/config.yaml --resplit
```

This will:
1. Split `raw/` → `processed/{train,val,test}/`.
2. Fit a VLAD codebook for the SIFT stream (cached).
3. Precompute & cache classical features per image.
4. Train with **AdamW + CosineAnnealingLR**, **early stopping**, and
   **best-model checkpointing** (`outputs/checkpoints/best_model.pth`).
5. Evaluate the best model on the test split and write metrics, confusion
   matrix, ROC curve, training-history plot, and Grad-CAM samples to
   `outputs/results/`.

All hyperparameters — image size, batch size, learning rate, epochs, dropout,
backbone-freeze toggle, SIFT `nfeatures`, GLCM distances/angles, loss type,
scheduler and early-stopping settings — are controlled from
`configs/config.yaml`.

---

## Evaluation (standalone)

```bash
python -m src.training.evaluate \
    --config configs/config.yaml \
    --checkpoint outputs/checkpoints/best_model.pth \
    --split test
```

Outputs accuracy, precision, recall, F1, ROC-AUC, and saves a confusion-matrix
plot + metrics JSON to `outputs/results/`.

---

## Full health report (all metrics at once)

`health_report.py` is a single entry point that loads the best checkpoint and
runs a complete diagnostic across every available split:

```bash
python health_report.py
# or target specific splits / checkpoint:
python health_report.py --checkpoint outputs/checkpoints/best_model.pth --splits test
python health_report.py --splits train val test
```

It computes accuracy, balanced accuracy, precision/recall/F1 (per-class + macro +
weighted), specificity, ROC-AUC, PR-AUC, Matthews correlation, Cohen's kappa, and
confusion matrices, plus model-level health (parameter counts, checkpoint size,
inference latency). Outputs are written to `outputs/results/health/`:

- `health_report.json` — every metric, machine-readable
- `health_report.md` — human-readable summary tables
- `confusion_matrix_<split>.png`, `roc_curve_<split>.png`, `pr_curve_<split>.png`
- `roc_all_splits.png` — overlaid ROC for all splits

A summary table is also printed to the console.

---

## Inference (single image)

```bash
python inference.py \
    --image data/raw/cataract/some_image.jpg \
    --checkpoint outputs/checkpoints/best_model.pth \
    --config configs/config.yaml \
    --gradcam outputs/results/inference_gradcam.png   # optional
```

Prints, e.g.:

```
Prediction: Cataract
Confidence: 0.9731
Class probabilities: Normal=0.0269, Cataract=0.9731
```

`--gradcam` additionally saves a 3-panel figure (input, Grad-CAM on the GAIN
fusion layer, GAIN attention map) confirming the model focuses on the lens region.

---

## Reproducibility

`src/utils/helpers.py:seed_everything` seeds `random`, `numpy`, `torch`,
CUDA, and sets deterministic cuDNN. The seed is configured in
`configs/config.yaml` (`project.seed`).

---

## Notes & design choices

- **Multi-scale → backbone channels:** the concatenated multi-scale features are
  projected back to 3 channels via a 1×1 conv so the ImageNet-pretrained
  MobileNetV3 and Swin backbones can consume them directly.
- **Classical feature caching:** SIFT/GLCM extraction is expensive and
  deterministic per image, so vectors are cached under `outputs/.classical_cache/`.
- **GLCM 5-feature vector:** each of the 5 Haralick properties (contrast,
  dissimilarity, homogeneity, energy, correlation) is averaged across the
  configured distances/angles into a single scalar.
- **GAIN attention** is a sigmoid spatial map applied to the fused features; the
  1×1 fusion conv is the Grad-CAM target layer.
```
