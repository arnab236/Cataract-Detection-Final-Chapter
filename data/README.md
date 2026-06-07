# Dataset

This project uses **two** datasets that share the same folder convention
(an `ImageFolder` layout: one sub-folder per class).

```
data/
├── binary/            # Cataract vs. Normal
│   ├── train/
│   │   ├── cataract/   *.jpg
│   │   └── normal/     *.jpg
│   ├── val/
│   │   ├── cataract/
│   │   └── normal/
│   └── test/
│       ├── cataract/
│       └── normal/
│
└── severity/          # Only cataract eyes, graded by severity
    ├── train/
    │   ├── mild/
    │   ├── moderate/
    │   └── severe/
    ├── val/  (mild | moderate | severe)
    └── test/ (mild | moderate | severe)
```

## Option A — quick smoke test (synthetic images)

To verify the whole pipeline runs before you download anything:

```bash
python scripts/make_dummy_data.py --per-class 60
```

This fabricates simple synthetic eye images (clear pupil = normal, increasingly
cloudy lens = cataract / higher severity). **It is only for testing the code
path — accuracy on synthetic data is meaningless.**

## Option B — a real dataset (recommended)

Popular public sources:

- **Kaggle: "Cataract dataset"** (normal vs. cataract eye images)
- **Kaggle: "Ocular Disease Recognition (ODIR-5K)"** — has a cataract label
- Any labelled slit-lamp / fundus image set you have access to

Download it, arrange the raw images as:

```
raw/
├── cataract/ *.jpg
└── normal/   *.jpg
```

then split into train/val/test automatically:

```bash
python scripts/prepare_data.py --src raw --task binary --val 0.15 --test 0.15
```

For severity grading you need cataract images labelled mild/moderate/severe
(e.g. by LOCS III grade or a clinician's label):

```bash
raw_severity/
├── mild/
├── moderate/
└── severe/

python scripts/prepare_data.py --src raw_severity --task severity
```

## Notes
- Images can be any size; they are resized to **224×224** automatically.
- Classical CV features (SIFT + GLCM) are computed once per image and cached in
  `data/binary/.feat_cache/` and `data/severity/.feat_cache/` to speed up epochs.
  Delete those folders if you change the feature configuration in `config.py`.
