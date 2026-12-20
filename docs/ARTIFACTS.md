# Artifacts and Evidence Ledger

Every number in the reports should trace to a committed file produced by a
named script. This page maps artifacts to the command that writes them.

## Primary artifacts

| Artifact | Written by | Contents |
|---|---|---|
| `reports/results.json` | `src/run_pipeline.py` | Full classical-run metrics, provenance, robustness, localisation, leakage check |
| `reports/current_status.html` | `src/run_pipeline.py` | Self-contained dashboard |
| `reports/multiseed_summary.json` | `src/run_pipeline.py` | Repeated-seed metrics |
| `reports/external_datasets_results.json` | `src/run_pipeline.py` | Zero-shot COVERAGE and Columbia results |
| `reports/arms/deep_resnet/deep_results.json` | `src/deep_detector.py` | Model 3 metrics and provenance |
| `reports/arms/hybrid/hybrid_results.json` | `src/hybrid_detector.py` | Model 4 metrics and provenance |
| `reports/arms/segmentation_unet/segmentation_results.json` | `src/segmentation_unet.py` | U-Net Dice/IoU/false-positive area |
| `reports/arms/casia2_mod/results.json` | `src/run_pipeline.py --arm casia2_mod` | Format-normalised classical run |
| `reports/protection_artifacts/audit_record.json` | `src/protection.py` | Hash and AES-GCM check results |
| `models/forensic_detector.joblib` | `src/train.py` | Fitted detector, threshold, metadata |
| `figures/*.png`, `figures/*.svg` | `src/visualize.py` | Figures and editable diagram |

## Provenance fields

`results.json` records:

- seed, corpus name, dataset list, and image/source counts;
- feature count, feature version, and feature groups;
- selected model and the models compared;
- augmentation conditions and extra training rows;
- the validation-selected threshold;
- bootstrap method and replicate count;
- group-leakage check result.

Deep and hybrid arms additionally record architecture, checkpoint, parameter
count, epochs, batch size, learning rate, and torch versions.

## Rules

- Regenerate tables from the JSON; never retype a number.
- Do not commit absolute paths. Portable helpers keep records checkout-safe.
- A run whose leakage check fails is invalid regardless of its metrics.
- Weak results stay in the artifact. Deleting an inconvenient arm is not
  allowed.
