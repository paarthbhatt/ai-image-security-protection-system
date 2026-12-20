# Models and Evaluation

Four model families are compared on the same scene-grouped splits. All share
one threshold rule: choose it on validation only.

## Protocol

- **Primary corpus:** CASIA v2.0 (real forgeries): 12,614 images (7,491
  authentic / 5,123 tampered), 6,523 linked scenes, split 8,739 / 1,940 / 1,935.
  Validation-selected threshold: `0.36`.
- **Metrics:** accuracy, precision, recall, F1, ROC-AUC, PR-AUC, MCC, confusion
  matrix, plus 400-replicate percentile bootstrap 95% CIs.
- **Leakage:** no source scene crosses splits (`group_leakage_check.passed=true`).
- **Augmentation:** JPEG q90/q70/q50/q30, noise, blur copies of training rows.
- **Threshold selection:** `train.select_threshold` maximizes validation balanced
  accuracy over 181 candidates in `[0.05, 0.95]`.

## Models

### Model 1 — Logistic Regression

StandardScaler + balanced L2 logistic regression (`max_iter=3000`) over 143
features. Interpretable baseline.

| ACC | P | R | F1 | ROC-AUC | MCC |
|---:|---:|---:|---:|---:|---:|
| 0.8021 | 0.7105 | 0.8269 | 0.7643 | 0.8744 | 0.6005 |

### Model 2 — HistGradientBoosting (primary classical)

400 iterations, lr 0.06, 31 leaves, min leaf 20, L2 1.0, over 143 features.

| ACC | P | R | F1 | ROC-AUC | PR-AUC | MCC |
|---:|---:|---:|---:|---:|---:|---:|
| 0.8718 | 0.7976 | 0.8975 | 0.8446 | 0.9430 | 0.8906 | 0.7399 |

Test AUC 95% CI: **0.933–0.953**. Random forest scored 0.9394 AUC on the same
split, so the boosted model's edge is small and should not be over-read.

### Model 3 — Fine-tuned ResNet-18

Fine-tuned at 224×224 with the same split and threshold rule (no classical
augmentation). Script: `src/deep_detector.py`.

| ACC | P | R | F1 | ROC-AUC | MCC |
|---:|---:|---:|---:|---:|---:|
| 0.7618 | 0.6533 | 0.8229 | 0.7283 | 0.8221 | 0.5322 |

### Model 4 — Hybrid (ResNet + Forensics)

Concatenates the 512-D ResNet embedding with the 143 forensic features into a
655-D representation and fits a tree ensemble (`src/hybrid_detector.py`).

| ACC | P | R | F1 | ROC-AUC | PR-AUC | MCC |
|---:|---:|---:|---:|---:|---:|---:|
| 0.9096 | 0.8538 | 0.9254 | 0.8882 | 0.9725 | 0.9528 | 0.8143 |

## Reading these numbers

- The 0.94–0.97 in-domain figures are **format-confounded** on CASIA, where
  authentic and tampered files often differ in container. The format-normalised
  run (`--arm casia2_mod`) is the fairer comparison and lands near 0.873
  accuracy for the classical model.
- Zero-shot transfer is at chance on COVERAGE and Columbia for every model;
  see `reports/external_datasets_results.json`. A single-corpus score does not
  survive a change of camera or post-processing chain.
- Per-family breakdowns are in each result file. Copy-move has only 101 test
  images, so its interval is wide.
- Deep and hybrid results are separate arms; they reuse the same benchmark CSV
  and split definition so the comparison is like-for-like.
