# Pipeline and Commands

`src/run_pipeline.py` is the main end-to-end entry point. It can build a
synthetic benchmark, evaluate a real benchmark, run external zero-shot tests,
and regenerate the figures/dashboard.

## End-to-end run

```bash
cd researchproject
./.venv/bin/python -u src/run_pipeline.py \
    --real-dataset casia2 \
    --localise-limit 240 \
    --cross-dataset comofod \
    --cross-localise-limit 120 \
    --cross-variants 4
```

More complete external evaluation used for the report:

```bash
.venv/bin/python -u src/run_pipeline.py \
    --real-dataset casia2 \
    --cross-dataset coverage,columbia,comofod \
    --cross-localise-limit 120 --cross-variants 4
```

## Frequent options

| Option | Default | Purpose |
|---|---|---|
| `--dataset` | `cifar10` | Synthetic natural-image source (`cifar10` or `digits`) |
| `--source-images` | `3000` | Number of source images for synthetic benchmark |
| `--real-dataset` | none | Real forensic corpus under `--real-root` (for example `casia2`) |
| `--real-root` | `data/real` | Root directory containing real datasets |
| `--max-images` | none | Cap rows before splitting (stratified) |
| `--families` | `copy_move,splicing,removal` | Manipulation families for synthetic mode |
| `--seeds` | `42` | Comma-separated seeds; extra seeds repeat training |
| `--force` | off | Rebuild benchmark from scratch |
| `--recompute-features` | off | Ignore feature cache and re-extract |
| `--skip-robustness` | off | Skip the nine-condition robustness sweep |
| `--no-augment` | off | Disable training augmentation |
| `--augment-fraction` | `0.5` | Fraction of training rows augmented |
| `--localise-limit` | `240` | Max images for in-domain region localisation |
| `--cross-dataset` | empty | Comma-separated external corpora for zero-shot |
| `--cross-localise-limit` | `120` | Max images per external corpus for localisation |
| `--cross-variants` | `4` | Max variants per external scene |
| `--arm` | empty | Write artifacts to an arm subdirectory |

## Stages

### 1. Build or load benchmark

For real data, `sources.load_real_forgery_dataset` discovers folder roles
(`Au`/`Tp`, masks, etc.), derives scene keys, assigns grouped splits, and
records dataset metadata. For synthetic mode, `dataset.py` builds authentic and
manipulated records with masks from CIFAR-10/digits sources.

Missing or incomplete downloads are fatal by default; `--allow-fallback`
explicitly permits the digits fallback for development only.

### 2. Cache/extract features

The 143 features are extracted per image with a parallel worker pool. A
`.npz` cache in `data/processed/` is keyed by a content fingerprint plus
`FEATURE_VERSION`; changing either invalidates the cache.

### 3. Train and select

`train_and_evaluate`:

- fits the model zoo on train, with optional augmented copies of training rows;
- picks the threshold that maximises validation balanced accuracy;
- selects the model using validation ROC-AUC only;
- evaluates on test with bootstrap confidence intervals;
- computes per-family metrics, robustness sweep, feature importances, and the
  group-leakage check;
- optionally computes localisation metrics using the configured limit;
- writes `models/forensic_detector.joblib`, `reports/results.json`, and
  figure-ready data.

### 4. Protection check

`protection.run_protection_checks` runs on a test image:

- SHA-256 matches the original;
- a one-byte mutation is rejected by hash verification;
- AES-GCM round-trip recovers the plaintext;
- flipping a ciphertext byte causes decryption rejection.

It writes `reports/protection_artifacts/audit_record.json` and a mutated copy.

### 5. Zero-shot external evaluation

If `--cross-dataset` is set, `cross_dataset.evaluate_cross_dataset` scores each
external corpus once using the already-trained model and inherited thresholds.
Results are attached under `results["cross_dataset"]`; it never retrains or
re-tunes on external data.

### 6. Outputs

- `reports/results.json` — full metrics/provenance.
- `reports/current_status.html` — self-contained dashboard.
- `figures/*.png` and `figures/system_diagram.svg` — generated figures.
- `presentation/current_status.md` — talk track and ledger.
- For extra seeds, `reports/multiseed.json`.

## Specialised commands

### Deep baseline (Model 3)

```bash
.venv/bin/python src/deep_detector.py \
    --benchmark data/processed/benchmark_casia2.csv \
    --out reports/arms/deep_resnet
```

Supports `--architecture resnet18|resnet50`, `--weights imagenet|scratch`,
`--dry-run`, `--cpu`, `--limit`, `--epochs`, `--batch-size`, and
`--cross-dataset`.

### Hybrid detector (Model 4)

```bash
.venv/bin/python src/hybrid_detector.py \
    --benchmark data/processed/benchmark_casia2.csv \
    --weights reports/arms/deep_resnet/resnet18.pt \
    --out reports/arms/hybrid
```

It extracts 512-D ResNet embeddings, concatenates the 143 forensic features,
and fits a tree ensemble on the same split.

### U-Net segmentation

```bash
.venv/bin/python src/segmentation_unet.py \
    --benchmark data/processed/benchmark_casia2.csv \
    --out reports/arms/segmentation_unet
```

### Modified CASIA

```bash
.venv/bin/python src/modified_casia.py
# then evaluate with:
.venv/bin/python src/run_pipeline.py --real-dataset casia2_mod --arm casia2_mod
```

### Cross-dataset helper

`src/cross_dataset.py` can also be invoked by the pipeline for external
corpora; the protocol contract is in the module docstring.

## Synthetic mode caveat

Synthetic benchmarks are for development and controlled debugging. Their
manipulations are generated by this project, so synthetic numbers must never be
reported as evidence of detecting real human forgeries. The dashboard labels
`experiment.benchmark_kind` accordingly.

## Runtime expectations

Cold feature extraction over CASIA is the dominant cost; warm cached runs are
much faster. GPU is required for practical ResNet/U-Net training; the classical
pipeline runs on CPU. Run Python with `-u` when streaming logs to avoid
buffered-pipe confusion.
