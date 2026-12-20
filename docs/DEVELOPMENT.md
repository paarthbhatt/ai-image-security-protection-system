# Development Setup

## Requirements

- Python 3.11+ (the code uses `X | Y` type syntax).
- CPU is enough for the classical pipeline; a CUDA GPU is needed for practical
  ResNet/U-Net training.

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`requirements.txt` covers the classical stack. Torch is listed separately
because the CUDA wheel index differs by machine:

```bash
.venv/bin/pip install torch torchvision \
    --index-url https://download.pytorch.org/whl/cu132
```

## Data

Real corpora are not committed. Place them under `data/real/` in the layout
described in [REAL-DATASETS.md](REAL-DATASETS.md). The pipeline refuses to fall
back to synthetic data unless `--allow-fallback` is passed.

## Common commands

```bash
# tests
.venv/bin/python -m unittest discover -s tests -t .

# full classical run
.venv/bin/python -u src/run_pipeline.py --real-dataset casia2 \
    --localise-limit 240 --cross-dataset comofod,coverage,columbia \
    --cross-localise-limit 120 --cross-variants 4

# deep and hybrid arms
.venv/bin/python src/deep_detector.py --benchmark data/processed/benchmark_casia2.csv \
    --out reports/arms/deep_resnet
.venv/bin/python src/hybrid_detector.py --benchmark data/processed/benchmark_casia2.csv \
    --weights reports/arms/deep_resnet/resnet18.pt --out reports/arms/hybrid

# demos
.venv/bin/python demo.py
.venv/bin/python app.py --port 8000
```

## Conventions

- Run Python with `-u` when piping logs; buffered output makes long runs look
  hung.
- Bump `FEATURE_VERSION` in `src/features.py` whenever the feature layout
  changes, or caches will silently serve the old vectors.
- Keep committed artifacts free of absolute paths; `test_artifact_hygiene.py`
  enforces this.
- Do not tune thresholds or model choice on test data.

## Repository layout

See [ARCHITECTURE.md](ARCHITECTURE.md) for the module map and
[PIPELINE.md](PIPELINE.md) for stage-by-stage commands.
