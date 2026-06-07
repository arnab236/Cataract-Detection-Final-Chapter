# MS-GAIN — Cataract Detection

**Multi-Stream Guided Attention Inference Network**  
4-class classification: Normal | Mild Cataract | Moderate Cataract | Severe Cataract

---

## Architecture overview

```
Input (224×224)
  ├─ Stream A  →  3×3 / 5×5 / 7×7 Conv + BN + ReLU  →  Concat (192ch)  ──┐
  ├─ Stream B  →  MobileNetV3-Large  →  Feature Adapter ←─────────────────┘
  │              (1×1 Conv + residual add, resolves dim mismatch)
  │              → Swin-style Attention Blocks (2×)  →  7×7×256
  └─ Stream C  →  SuperPoint encoder  +  GLCM projection  →  7×7×256

GAIN Block (novel)
  ├─ CBAM spatial gate on deep features (lens-region mask)
  ├─ 1×1 Conv align on classical features
  └─ α·attended_deep + (1−α)·classical   (α is a learnable scalar)

GAP  →  Dropout(0.4)  →  FC(256 → 4)  →  Softmax
```

### Key novelties (vs prior work)
| Contribution | What it does |
|---|---|
| **Differentiable classical stream** | SuperPoint replaces non-trainable SIFT; GLCM projected to spatial map for full end-to-end gradient flow |
| **Feature Adapter** | 1×1 Conv + residual add resolves dimension mismatch between Stream A concat and MobileNetV3 before Swin ingestion |
| **Learnable α fusion** | Sigmoid-gated weighted sum; network learns how much to trust deep vs classical features |
| **CBAM on lens region** | Spatial attention suppresses iris/sclera/background before fusion — clinically justified |

### Loss design for low false negatives
- **Focal Loss** (γ=2) — focuses on hard misclassified samples
- **Class weights** — cataract classes receive higher weight than normal
- **Sensitivity Regulariser** — directly maximises P(cataract) for cataract samples

---

## Project structure

```
Project-Cataract/
├── dataset/
│   ├── train/
│   │   ├── normal/        ← place Normal eye images here
│   │   ├── mild/          ← Mild cataract images
│   │   ├── moderate/      ← Moderate cataract images
│   │   └── severe/        ← Severe cataract images
│   ├── val/               ← same 4 sub-folders
│   └── test/              ← same 4 sub-folders
├── src/
│   ├── config.py          ← all hyperparameters in one place
│   ├── model.py           ← MS-GAIN architecture
│   ├── dataset.py         ← data loading + GLCM computation
│   ├── losses.py          ← Focal + Sensitivity Regulariser
│   ├── train.py           ← training loop
│   ├── evaluate.py        ← metrics, confusion matrix, ROC curves
│   ├── predict.py         ← single-image / folder inference
│   └── plot_training.py   ← plot training curves
├── checkpoints/           ← saved model weights (auto-created)
├── results/               ← reports, plots (auto-created)
├── requirements.txt
└── README.md
```

---

## 1. Environment setup

> Requires **Python ≥ 3.10** and **PyTorch ≥ 2.1**.  
> A CUDA-capable GPU is strongly recommended for training; CPU works but is slow.

```powershell
# (Windows PowerShell — run from Project-Cataract directory)

# 1. Create a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install PyTorch  (pick the right CUDA version from https://pytorch.org/get-started)
#    Example for CUDA 12.1:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

#    CPU-only (slower training):
pip install torch torchvision

# 3. Install remaining dependencies
pip install -r requirements.txt
```

---

## 2. Dataset preparation

Place images in the correct sub-folders:

```
dataset/train/normal/     ← ~70 % of your normal images
dataset/train/mild/       ← ~70 % of mild cataract images
dataset/train/moderate/   ← etc.
dataset/train/severe/
dataset/val/normal/       ← ~15 % for validation
...
dataset/test/normal/      ← ~15 % held-out test set
...
```

**Supported formats:** `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`

### Recommended public datasets
| Dataset | Link | Notes |
|---|---|---|
| Kaggle Cataract Dataset | https://www.kaggle.com/datasets/jr2ngb/cataractdataset | Binary (cataract / normal); relabel severity manually |
| ORIGA / RIM-ONE | Various | Fundus images |
| Slit-lamp photos | clinical partners | Best for severity grading |

**Minimum images per class (for reliable training):** ~200 train, ~50 val, ~50 test.

---

## 3. Configure hyperparameters

Open `src/config.py` and edit the values if needed. Key fields:

| Field | Default | Description |
|---|---|---|
| `batch_size` | 16 | Reduce to 8 if GPU OOM |
| `num_epochs` | 60 | More epochs = better, early-stopping protects |
| `lr` | 3e-4 | Learning rate |
| `class_weights` | (0.5, 1.5, 1.8, 2.0) | Higher → fewer false negatives for cataract |
| `lambda_fn` | 0.35 | Sensitivity-regulariser strength |
| `num_workers` | 0 | Keep 0 on Windows; set 4+ on Linux |
| `mixed_precision` | True | AMP — set False if errors on older GPU |

---

## 4. Train

```powershell
# From the Project-Cataract directory with .venv active:
python src/train.py

# Override specific args:
python src/train.py --epochs 80 --batch_size 8 --lr 1e-4
```

Progress is printed every epoch:

```
  Ep    TLoss    TAcc    TF1  TSens    VLoss    VAcc    VF1  VSens           LR    Time
-------------------------------------------------------------------------------------
   1   1.2345  0.6120  0.5890 0.7200   1.1890  0.6340  0.6010 0.7450   3.00e-05  42.3s  ✓
   2   ...
```

`✓` marks when the best checkpoint is updated.  
Best model saved to: `checkpoints/best_model.pth`

---

## 5. Evaluate

Run after training to get all metrics on the **test** set:

```powershell
python src/evaluate.py                        # uses test split by default
python src/evaluate.py --split val            # evaluate on validation split
python src/evaluate.py --ckpt checkpoints/best_model.pth --split test
```

**Output files in `results/`:**

| File | Contents |
|---|---|
| `metrics_report_test.txt` | Per-class precision / recall / F1 + binary cataract stats |
| `metrics_summary_test.json` | Machine-readable dict of all numbers |
| `confusion_matrix_test.png` | Raw counts + normalised heat-map |
| `roc_curves_test.png` | One-vs-rest ROC curve per class with AUC |

**Sample output:**

```
=================================================================
  EVALUATION REPORT
=================================================================
              precision    recall  f1-score   support
      normal       0.96      0.94      0.95       120
        mild       0.88      0.91      0.89        80
    moderate       0.90      0.93      0.91        70
      severe       0.94      0.96      0.95        50

  Overall accuracy        : 0.9262
  Macro F1                : 0.9250
  -- Binary: Cataract vs Normal --
  Sensitivity (recall)    : 0.9380    ← very few missed cataracts
  False Negative Rate     : 0.0620    ← target < 0.10
```

---

## 6. Plot training curves

```powershell
python src/plot_training.py
# → results/training_curves.png
```

---

## 7. Predict on new images

```powershell
# Single image
python src/predict.py --input path/to/eye.jpg

# All images in a folder
python src/predict.py --input path/to/images/

# Custom checkpoint
python src/predict.py --input eye.jpg --ckpt checkpoints/best_model.pth
```

**Example output:**

```
  File       : eye.jpg
  Prediction : MODERATE CATARACT
  Confidence : 87.3%  ██████████████████████████
  Probabilities:
              normal :  5.1%  █
        mild cataract:  7.6%  █
    moderate cataract: 87.3%  █████████████████
      severe cataract:  0.0%
```

---

## 8. Tips for high accuracy & low false negatives

1. **Balance your dataset.** The `WeightedRandomSampler` in `dataset.py` already over-samples minority classes, but more data is always better.
2. **Increase `class_weights` for severe/moderate** if your FNR is too high.
3. **Increase `lambda_fn`** (sensitivity regulariser) — try 0.5 or 0.6.
4. **Use TTA (test-time augmentation)** — run inference 5× with random flips/crops and average probabilities (not included, but easy to add in `predict.py`).
5. **Pre-train on ImageNet** — MobileNetV3 backbone is already pre-trained; the Swin blocks initialise randomly but converge quickly with the warmup schedule.
6. **Minimum 200 images per class.** Below that, augmentation carries too much weight.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `CUDA out of memory` | Reduce `batch_size` to 8 or 4 in `config.py` |
| `No images found` | Check folder names match exactly: `normal`, `mild`, `moderate`, `severe` |
| `RuntimeError: size mismatch` loading checkpoint | Make sure `config.py` values match the checkpoint you're loading |
| Slow on CPU | Expected — use a GPU for training; CPU is fine for inference |
| Windows `num_workers` error | Keep `num_workers = 0` in `config.py` (default) |

---

*MS-GAIN — Multi-Stream Guided Attention Inference Network — Cataract Detection*
