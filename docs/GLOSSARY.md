# Glossary

## Corpora

- **CASIA v2.0** — primary real-forgery corpus: 7,491 authentic and 5,123
  tampered images from 6,523 linked scenes.
- **Modified CASIA (`casia2_mod`)** — class-balanced variant built by
  `src/modified_casia.py`; uncompressed originals are recompressed so file
  format is not a shortcut.
- **CoMoFoD** — copy-move corpus used zero-shot.
- **COVERAGE** — copy-move corpus with similar-object distractors, used
  zero-shot.
- **Columbia Splicing** — uncompressed BMP splicing corpus, used zero-shot.

## Splits and leakage

- **Scene group (`source_id`)** — images derived from the same source scene.
  Splits are assigned at group level.
- **Group leakage** — a scene appearing in more than one split. The run is
  invalid if `group_leakage_check.passed` is false.
- **Threshold** — probability cut-off chosen on validation balanced accuracy
  and then frozen for test.

## Features

- **SRM** — Spatial Rich Model high-pass residuals, 72 features.
- **ELA** — Error Level Analysis; recompress at fixed quality and measure the
  residual, 16 features.
- **Noise features** — wavelet/MAD noise-variance summaries, 5 features.
- **JPEG features** — 8×8 blockiness and DCT profile, 4 features.
- **Copy-move features** — duplicate DCT-block matching and offset clustering,
  8 features.
- **Global/chroma** — scene, edge, and colour summaries, 38 features.
- **`FEATURE_VERSION`** — string that keys the feature cache; bump it on layout
  changes.

## Metrics

- **ROC-AUC** — threshold-free ranking quality.
- **PR-AUC** — precision/recall area; more informative under class imbalance.
- **Balanced accuracy** — mean of per-class recall; used to pick thresholds.
- **MCC** — Matthews correlation coefficient; robust to imbalance.
- **Dice / IoU** — overlap between predicted and ground-truth masks.
- **False-positive area** — fraction of an authentic image marked tampered.

## Artifacts

- **`reports/results.json`** — full classical-run metrics and provenance.
- **`reports/arms/`** — per-arm results (deep, hybrid, segmentation, modified
  CASIA).
- **`models/forensic_detector.joblib`** — fitted classical detector plus
  threshold and metadata.
- **Audit record** — `reports/protection_artifacts/audit_record.json`, written
  by the protection checks.

## Protection

- **SHA-256** — byte-level digest; detects any modification.
- **AES-256-GCM** — authenticated encryption; modified ciphertext fails to
  decrypt.
- **Nonce** — per-encryption random value, stored with the ciphertext.
