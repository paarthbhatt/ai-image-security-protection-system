# Architecture

## Purpose

The system screens images for manipulation using classical forensic features,
optional deep representations, and (optionally) a segmentation network. It
separately verifies byte-level integrity with SHA-256 and demonstrates
authenticated storage with AES-256-GCM. It returns risk scores and evidence,
not proof that an image is authentic.

## High-level layers

```
┌────────────────────────────────────────────────────────────────────┐
│ Interfaces                                                         │
│  demo.py (CLI screener)   app.py (local web prototype)             │
└───────────────┬─────────────────────────────┬──────────────────────┘
                │                             │
                ▼                             ▼
┌────────────────────────────────────────────────────────────────────┐
│ Orchestration / training                                           │
│  src/run_pipeline.py   src/train.py   src/cross_dataset.py          │
│  src/deep_detector.py  src/hybrid_detector.py  src/segmentation_unet│
│  src/modified_casia.py src/localise.py src/visualize.py             │
└───────────────┬─────────────────────────────┬──────────────────────┘
                │                             │
                ▼                             ▼
┌──────────────────────────────┐   ┌─────────────────────────────────┐
│ Data and features            │   │ Protection and reporting        │
│  src/sources.py              │   │  src/protection.py              │
│  src/dataset.py              │   │  src/visualize.py               │
│  src/features.py             │   │  reports/, figures/, presentation│
└──────────────────────────────┘   └─────────────────────────────────┘
```

## Module map

| Module | Responsibility |
|---|---|
| `src/sources.py` | Load natural corpora and real forensic benchmarks; normalise to a common row schema; scene grouping; grouped splits; content fingerprints. |
| `src/dataset.py` | Build the synthetic controlled benchmark from natural images (copy-move, splicing, removal) with masks. |
| `src/features.py` | Extract the 143-dimensional handcrafted forensic feature vector. |
| `src/train.py` | Fit the model zoo (logistic regression, random forest, HistGBDT), select thresholds on validation, bootstrap CIs, robustness sweep, leakage check, feature importances, localisation hooks, and artifact writing. |
| `src/localise.py` | Tile-based localisation using the image-level model and an ELA reference; Dice/IoU/hit-rate against masks. |
| `src/cross_dataset.py` | Zero-shot evaluation on external corpora using the inherited threshold and region thresholds. |
| `src/deep_detector.py` | Fine-tuned ResNet-18 (Model 3) using the same split, threshold rule, and metrics. |
| `src/hybrid_detector.py` | Model 4: combine 512-D ResNet embedding with 143 forensic features (655-D) and fit a tree ensemble. |
| `src/modified_casia.py` | Build the base paper's modified CASIA variant (random JPEG quality for uncompressed images, balanced classes). |
| `src/segmentation_unet.py` | Lightweight U-Net for pixel-level tamper masks; Dice/IoU/false-positive area. |
| `src/run_pipeline.py` | End-to-end CLI: load/build benchmark, train/evaluate, protection checks, cross-dataset evaluation, figures, dashboard. |
| `src/visualize.py` | Matplotlib figures, editable SVG, HTML dashboard, and presentation markdown. |
| `src/protection.py` | SHA-256 hashing, AES-GCM encrypt/decrypt, and deterministic audit records. |
| `demo.py` | Interactive CLI screening with crypto, Model 2/4 predictions, and ELA map. |
| `app.py` | Standard-library HTTP server with web UI and API for screening and vault demos. |

## Data model

All loaders aim to produce rows with a shared schema:

| Column | Meaning |
|---|---|
| `sample_id` | Unique image/record identifier |
| `source_id` | Scene or source grouping key; prevents leakage across splits |
| `dataset` | Corpus name (for example `casia2`, `comofod`, `coverage`) |
| `label` | `0` authentic, `1` manipulated |
| `tamper_type` | `authentic`, `copy_move`, `splicing`, etc. |
| `image_path` | Path to image (normalised pragmatically for checkouts) |
| `mask_path` | Ground-truth mask path, or empty |
| `split` | `train`, `validation`, or `test` |

## Pipeline flow

1. **Acquire/load** images via `sources.py` (or build synthetic edits via
   `dataset.py`).
2. **Group scenes** (`source_id`) and assign splits at group level so no scene
   appears in more than one split.
3. **Extract** the 143 forensic features with a content-fingerprinted cache.
4. **Train** candidate classical models and choose the winner on validation
   ROC-AUC. Augment training rows with degraded copies (JPEG, noise, blur).
5. **Evaluate** on held-out test with ROC-AUC, PR-AUC, accuracy, precision,
   recall, F1, MCC, confusion matrix, bootstrap CIs, per-family breakdown,
   leakage check, and robustness sweep.
6. **Localise** using tiled rescoring and ELA, scored with Dice/IoU and
   false-positive area on authentic images.
7. **Transfer** zero-shot to external corpora with inherited thresholds.
8. **Protect** with SHA-256 and AES-GCM checks; write an audit record.
9. **Report** via `reports/results.json`, `figures/*.png`, editable SVG, HTML
   dashboard, and presentation markdown.

## Design principles

- **Leakage control:** source-group splits are enforced and tested; external
  corpora never influence training, thresholds, or choice of region thresholds.
- **Honest reporting:** weak results are retained; model comparison includes
  simpler baselines; thresholds are chosen on validation only.
- **Reproducibility:** seeds are explicit, cached features are keyed to a
  feature version and content fingerprint, and results carry provenance.
- **Separation:** dataset access, feature extraction, model fitting, protection,
  and visual reporting are separate modules.

## Storage and artifacts

| Location | Contents |
|---|---|
| `data/raw/` | Raw/downloaded corpora (ignored or documented, not committed) |
| `data/processed/` | Benchmark CSVs, feature caches, metadata |
| `models/` | Saved joblib detectors and metadata |
| `reports/` | `results.json`, dashboard, panel results, audit records |
| `figures/` | Presentation figures and SVG |
| `presentation/` | Talk track and status markdown |
| `Project/` | Formal SE/AI submission documents, code copies, test evidence |
| `IEEE_Paper/` | LaTeX paper source and built PDF |
