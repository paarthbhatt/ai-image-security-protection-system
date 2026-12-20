# Documentation Index

This folder documents the AI-Based Image Security and Protection System as it
exists in the repository. The project is a reproducible research prototype for
image-manipulation screening, region localisation, and cryptographic integrity
protection.

## Core guides

| Document | Subject |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | System layers, module map, and data flow |
| [PIPELINE.md](PIPELINE.md) | End-to-end training/evaluation commands and artifacts |
| [FEATURES.md](FEATURES.md) | The 143 handcrafted forensic features |
| [MODELS.md](MODELS.md) | Four-model benchmark, protocols, and reported metrics |
| [SEGMENTATION.md](SEGMENTATION.md) | U-Net pixel-level localisation |
| [PROTECTION.md](PROTECTION.md) | SHA-256, AES-GCM, audit records, and limits |
| [DEMO_AND_APP.md](DEMO_AND_APP.md) | CLI screener and local web prototype |
| [TESTING.md](TESTING.md) | The 79-test unittest suite and invariants it enforces |
| [DEVELOPMENT.md](DEVELOPMENT.md) | Environment setup, dependencies, and workflow |
| [TROUBLESHOOTING.md](TROUBLESHOOTING.md) | Common setup, dataset, GPU, and cache issues |
| [GLOSSARY.md](GLOSSARY.md) | Terms, metrics, and file/artifact names |
| [ROADMAP.md](ROADMAP.md) | Current limitations and suggested next work |
| [ARTIFACTS.md](ARTIFACTS.md) | Evidence ledger mapping outputs to scripts |

## Research and protocol documents

- [BASELINE.md](BASELINE.md) — base paper citation, target numbers, and the
  shared evaluation protocol.
- [REAL-DATASETS.md](REAL-DATASETS.md) — corpus layouts, CASIA/CoMoFoD/COVERAGE
  notes, and scene-grouped splits.
- [TRANSFER-FINDING.md](TRANSFER-FINDING.md) — zero-shot CoMoFoD result and its
  mechanism.
- [TEAM-WORKFLOW.md](TEAM-WORKFLOW.md) — responsibilities, commands, and the
  evidence ledger.
- [`../docs_research_plan.md`](../docs_research_plan.md) — original research
  questions, threat model, and study design.
- [`../Project/README.md`](../Project/README.md) — academic submission package
  contents and team details.

## Quick commands

```bash
.venv/bin/python demo.py                              # dual live demo
.venv/bin/python demo.py --image path/to/image.jpg   # screen one image
.venv/bin/python -m unittest discover -s tests -t .   # 79 unit tests
.venv/bin/python app.py --port 8000                  # local web prototype
.venv/bin/python src/run_pipeline.py \
    --real-dataset casia2 --localise-limit 240 \
    --cross-dataset comofod,coverage,columbia \
    --cross-localise-limit 120 --cross-variants 4
```

## Evidence-first rule

Every number quoted in reports and presentations should trace to a committed
artifact under `reports/` or `figures/` produced by a named script. Where a
result is weak—such as region localisation Dice or zero-shot transfer on some
corpora—it is reported alongside the stronger in-domain screening metrics.
