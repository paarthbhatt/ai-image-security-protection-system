# Troubleshooting

## The pipeline says the dataset is missing

Real corpora are not committed. Check that `data/real/<name>/` matches the
layout in [REAL-DATASETS.md](REAL-DATASETS.md). The pipeline is fatal by design;
`--allow-fallback` exists only for synthetic development runs and must not be
used for reported numbers.

## Feature extraction is very slow

Cold extraction over CASIA is the dominant cost. Subsequent runs reuse the
`.npz` cache in `data/processed/` when the content fingerprint and
`FEATURE_VERSION` match. If you edited `src/features.py`, the cache is
intentionally invalidated and a cold run is required.

## "Cache written by another feature version is refused"

Expected. Either use the current code or delete the stale cache file and
re-extract. Do not hand-edit the cache.

## Out of memory during ResNet or U-Net training

- Lower `--batch-size`.
- Use `--cpu` only for a smoke test; it is far slower.
- Close other GPU processes; check with `nvidia-smi`.

## Torch is not installed

The classical pipeline does not need it. Install the CUDA wheel for your
machine:

```bash
.venv/bin/pip install torch torchvision \
    --index-url https://download.pytorch.org/whl/cu132
```

## The web app starts but panels are empty

`ModelRegistry` loads whatever artifacts exist. Train the corresponding arm
first, or accept the reduced demo. Missing weights are not an error.

## Port already in use

```bash
.venv/bin/python app.py --port 8010
```

## Results look too good on CASIA

That is the known format confound, not a bug. Quote the format-normalised run
(`--arm casia2_mod`) or the forensic-only ablation when discussing accuracy.
See [MODELS.md](MODELS.md).

## A metric in a report disagrees with the JSON

Reports should be generated from `reports/results.json`, never typed by hand.
If a table disagrees, regenerate it from the artifact rather than editing the
prose.

## Tests fail after a feature change

Feature count and layout are asserted in `test_artifact_hygiene.py`, and cache
behaviour in `test_feature_cache.py`. Update the tests together with the feature
change, then rerun a cold pipeline.

## Absolute paths appear in a committed report

`test_artifact_hygiene.py` should catch this. Use the portable path helpers in
`src/protection.py` and `src/run_pipeline.py` instead of writing `Path.resolve()`
into artifacts.
