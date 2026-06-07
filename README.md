# Cataract Eye Detection — Hybrid CNN + Classical-CV + GAIN

A deep-learning pipeline that detects **cataract vs. normal** eyes and grades
detected cataracts into **mild / moderate / severe**. It implements the exact
architecture from the project diagram:

```
Input (224×224×3)
        │
   ┌────┴───────────────────────────────────────────┐
   │  Multi-Scale Feature Extraction (Parallel)      │   ┌─────────────────────┐
   │  3×3 Conv + BN+ReLU                             │   │  Classical CV Stream │
   │  5×5 Conv + BN+ReLU   ──► Concatenate ──► 1×1   │   │  SIFT (keypoints)    │
   │  7×7 Conv + BN+ReLU                             │   │  + GLCM (texture)    │
   └────┬────────────────────────────────────────────┘   └──────────┬──────────┘
        │                                                            │
   MobileNetV3 + Swin Transformer Hybrid Backbone                    │
        │  (local CNN features + global self-attention)             │
        └──────────────►  GAIN  ◄───────────────────────────────────┘
              (Guided Attention, focuses on Lens Region)
                 1×1 Convolutional Fusion Layer
                              │
                  Global Average Pooling
                              │
                  Fully Connected (Softmax)
                              │
                  Output: Cataract vs. Normal
```

### How each architecture block maps to the code
| Diagram block | File |
|---|---|
| Multi-Scale Feature Extraction (3×3/5×5/7×7 → concat) | `src/multiscale.py` |
| Classical CV stream (SIFT + GLCM) | `src/classical_cv.py` |
| MobileNetV3 + Swin Transformer hybrid backbone | `src/backbone.py` |
| GAIN + 1×1 Conv fusion (lens attention) | `src/gain.py` |
| Full model (GAP → FC → Softmax) | `src/model.py` |
| Metrics (accuracy / precision / F1 / confusion matrix / ROC) | `src/metrics.py`, `evaluate.py` |
| Severity grading (mild/moderate/severe) | `data/severity/`, `train.py --task severity` |

---

## 1. Setup

> Requires **Python 3.9–3.11** and ideally an NVIDIA GPU (CPU works but is slow).

```bash
# from the project root
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell
# source .venv/bin/activate     # Linux / macOS

pip install --upgrade pip
pip install -r requirements.txt
```

**GPU users:** the line above installs a CPU-only PyTorch. For an NVIDIA GPU,
follow [`requirements-gpu.txt`](requirements-gpu.txt) instead — it installs the
CUDA build of torch/torchvision first, then everything else. Training then uses
the GPU automatically.

---

## 2. Get data into place

**Quick test (synthetic, runs in seconds):**
```bash
python scripts/make_dummy_data.py --per-class 60
```

**Real dataset (recommended for real accuracy):** see [`data/README.md`](data/README.md).
Briefly:
```bash
python scripts/prepare_data.py --src raw --task binary
python scripts/prepare_data.py --src raw_severity --task severity
```

---

## 3. Train

```bash
# Cataract vs. Normal
python train.py --task binary --epochs 30 --batch-size 16

# Severity grading: mild / moderate / severe
python train.py --task severity --epochs 30
```

Best checkpoints are saved to `outputs/models/`. Useful flags:
- `--cpu` — force CPU
- `--no-pretrained` — skip downloading ImageNet weights (fast smoke test)
- `--lr`, `--batch-size`, `--num-workers`

**False-negative control (key requirement):** training uses
- **focal loss** with the **cataract class up-weighted** (`positive_class_weight` in `config.py`),
- a **class-balanced sampler**, and
- a **decision threshold automatically tuned on the validation set** to guarantee
  recall ≥ `target_recall` (default **0.97**) — so the model errs toward catching
  cataracts rather than missing them.

The GAIN **attention-mining** loss forces the network's attention onto the actual
lens region (erasing the attended area must lower the cataract score).

---

## 4. Evaluate (accuracy, precision, F1, confusion matrix, ROC)

```bash
python evaluate.py --task binary       # uses the recall-tuned threshold
python evaluate.py --task severity
```

This prints a full report and writes:
- `outputs/results/metrics_<task>.json` — accuracy, precision, recall, F1,
  sensitivity, specificity, **false-negative count + rate**, ROC-AUC
- `outputs/results/metrics_<task>.txt` — per-class classification report
- `outputs/figures/confusion_<task>.png` — confusion-matrix heatmap
- `outputs/figures/roc_<task>.png` — ROC curve (binary)

---

## 5. Predict on a new image

```bash
# single image: Normal/Cataract, and if cataract -> mild/moderate/severe
python predict.py --image path/to/eye.jpg --save-attention

# whole folder
python predict.py --image path/to/folder/
```

Example output:
```
  diagnosis: Cataract
  cataract_probability: 0.94
  decision_threshold: 0.41
  severity: moderate
  severity_confidence: 0.78
  attention_overlay: outputs/figures/attention_eye.png   # heatmap over the lens
```

---

## 6. End-to-end smoke test (copy-paste)

```bash
pip install -r requirements.txt
python scripts/make_dummy_data.py --per-class 60
python train.py --task binary  --epochs 3 --no-pretrained
python train.py --task severity --epochs 3 --no-pretrained
python evaluate.py --task binary
python evaluate.py --task severity
python predict.py --image data/binary/test/cataract --save-attention
```

---

## 7. Explore results visually (notebook)

A Jupyter notebook plots training curves, the confusion matrix, ROC, sample
predictions with **attention overlays**, and the severity results:

```bash
pip install jupyterlab          # if not already installed
jupyter lab                      # then open notebooks/explore_results.ipynb
```

Run the cells top to bottom (train the models first so the checkpoints exist).

---

## Project layout
```
.
├── config.py              # all hyper-parameters & paths
├── train.py               # training (binary / severity)
├── evaluate.py            # metrics + confusion matrix + ROC
├── predict.py             # inference: diagnosis + severity + attention map
├── requirements.txt       # CPU install
├── requirements-gpu.txt   # CUDA install instructions
├── notebooks/
│   └── explore_results.ipynb   # visual results explorer
├── data/                  # datasets (see data/README.md)
├── scripts/
│   ├── make_dummy_data.py # synthetic data for smoke testing
│   └── prepare_data.py    # split a raw dataset into train/val/test
├── src/
│   ├── multiscale.py      # 3×3/5×5/7×7 multi-scale extractor
│   ├── classical_cv.py    # SIFT + GLCM features
│   ├── backbone.py        # MobileNetV3 + Swin hybrid
│   ├── gain.py            # guided attention + 1×1 conv fusion
│   ├── model.py           # full network
│   ├── dataset.py         # dataloaders + feature caching + balancing
│   ├── losses.py          # focal loss (FN-aware)
│   ├── engine.py          # train / eval loops
│   ├── metrics.py         # metrics + plots + threshold tuning
│   └── utils.py           # seeding, checkpoints
└── outputs/               # models, results, figures, logs
```

## Tips for high accuracy & low false negatives
1. **Use a real, balanced, high-quality dataset** — this matters more than any
   model tweak.
2. Keep `pretrained_backbone = True` (ImageNet weights) — big accuracy boost.
3. Train longer (30–60 epochs) and watch `val_recall_cataract`.
4. Raise `positive_class_weight` / `target_recall` in `config.py` to push false
   negatives down further (trades off some specificity).
5. Inspect the attention overlays — they should land on the lens, not the eyelid.
```
