# Testing

The suite is standard-library `unittest`; no pytest dependency.

```bash
.venv/bin/python -m unittest discover -s tests -t .   # 79 tests
```

## Test modules

| File | Focus |
|---|---|
| `test_metric_contracts.py` | Metric definitions and balanced accuracy vs accuracy |
| `test_feature_cache.py` | Cache keys, invalidation, reordered frames, feature versions |
| `test_artifact_hygiene.py` | Feature count/layout, artifact and path contracts |
| `test_copymove_group_is_alive.py` | Copy-move features vary; shifted duplicates collapse |
| `test_modified_casia.py` | Modified-CASIA conversion and label handling |
| `test_deep_detector.py` | Architecture validation, positional-head bug, dry run |
| `test_hybrid_detector.py` | Embedding/feature fusion dimensions and contracts |
| `fixtures.py` | Shared synthetic images and frames |

## What the tests protect

- **Metric provenance.** Every reported metric is computed in one place
  (`src/train.py::_metrics`), so a number in a table cannot come from a
  different formula than its neighbour.
- **Leakage and splits.** A fold missing a class, an absent fold, or a
  reordered frame is fatal rather than silently accepted.
- **Feature liveness.** A feature group that is identically zero is caught;
  this is how the dead copy-move group was found.
- **Cache correctness.** A cache written under another feature version is
  refused; a matching cache stops re-extraction.
- **Deep-model shape bugs.** The positional-head test pins the bug where a
  one-logit head could silently return a single class.
- **Artifact hygiene.** Committed reports must not embed absolute home paths.

## Running a subset

```bash
.venv/bin/python -m unittest tests.test_metric_contracts -v
.venv/bin/python -m unittest tests.test_feature_cache -v
```

## Continuous expectations

- Tests must pass on CPU without dataset downloads; fixtures are synthetic.
- GPU tests are skipped when CUDA is unavailable.
- A failing leakage check invalidates the run, not just the test.
