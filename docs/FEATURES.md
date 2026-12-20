# Forensic Feature Set

`src/features.py` extracts **143 handcrafted features** per image. The design
follows image-forensics and steganalysis literature rather than raw pixel color
statistics, because global content statistics are easily affected by benign
brightness changes.

`FEATURE_VERSION` is currently `2026-11-dct-block-copymove`. Changing the
layout requires bumping this version so caches are invalidated.

## Feature groups

| Group | Count | Signal | Purpose |
|---|---:|---|---|
| `srm` | 72 | High-pass residual responses | Suppresses scene content and exposes noise/quantisation traces altered by splicing or recompression |
| `ela` | 16 | Error Level Analysis residuals | Recompress at fixed qualities and measure residual magnitude, dispersion, and max/mean relationships |
| `noise` | 5 | Wavelet-domain noise variance | Local noise inconsistency between spliced regions and host |
| `jpeg` | 4 | 8×8 blockiness and DCT profile | Detect recompression and grid misalignment |
| `copymove` | 8 | Duplicate-block matching and offset clustering | Find duplicated regions via DCT descriptors and displacement offsets |
| `global` + `chroma` | 38 | Grayscale/edge/chroma context and geometry | Baseline scene context and color consistency |

Total: 72 + 16 + 5 + 4 + 8 + 38 = **143**.

## Details by group

### SRM (`_srm_features`)

- Builds high-pass residual kernels and inter-channel residuals.
- Summarises residuals with moments, entropy, sparsity, quantiles, and related
  residual statistics via `_residual_stats`.
- The residual view is intended to attenuate semantic content while retaining
  manipulation traces.

### ELA (`_ela_features`)

- Re-compresses the image at fixed JPEG qualities (q90/q75) and computes the
  pixel difference image.
- Emits block-level dispersion, mean/max ratio, and related error-level
  summaries (`_block_stats`).
- ELA is a cue, not a verdict: strong textures and resaving can produce high
  error levels too.

### Noise (`_wavelet_noise_variance`, `_noise_features`)

- Uses a wavelet decomposition (Daubechies/db2) to estimate noise variance with
  the MAD estimator, plus spatial dispersion.
- A spliced region often has a different imaging/noise history from its host.

### JPEG (`_jpeg_features`)

- Measures blockiness at the JPEG 8×8 grid and DCT high-frequency profile,
  including AC zero ratio.
- Signals whether compression history is consistent across the image.

### Copy-move (`_copymove_features`)

- Splits the image into 16×16 blocks (`_cm_blocks`).
- Builds unit-normalised low-frequency DCT descriptors (`_cm_descriptors`).
- Finds candidate pairs with similarity matching (`_cm_candidate_pairs`).
- Computes displacement offsets and clusters them to find repeated geometry
  rather than matching all flat texture pairs (`_copymove_features`).
- Outputs block count, matched pairs, largest cluster, offset entropy, peak
  ratio, and related statistics.

### Global and chroma (`_global_features`)

- Grayscale/edge histogram, saturation/chroma summaries, and simple geometry
  descriptors that provide context for the forensic groups.

## API

- `extract_features(image)` — extract from an RGB numpy array.
- `feature_names()` — ordered list of 143 names.
- `extract_frame(frame)` — batch extraction over a DataFrame's image paths.
- `_extract_one(path)` — single image; used by deep app/demo modules.
- `extract_paths(paths, transform=None, stage="...")` — parallel worker pool.

## Caching and determinism

- Feature caches use a SHA-256 content fingerprint of input paths plus
  `FEATURE_VERSION`; reordering rows or changing image pixels invalidates the
  cache by design.
- Cache reuse is covered by `tests/test_feature_cache.py`.
- Feature tests verify names/bounds, variance (no dead features), dimensions,
  and that changing images changes features.

## Interpreting the features

- Feature importances in `figures/feature_importances.png` and
  `reports/results.json` show which groups drive the fitted model.
- Ablation results in the README show that compression-shaped features
  (`jpeg` + `ela`) and content statistics carry substantial signal; the full
  set performs differently from isolated forensic-only groups.
- Feature counts and live layout are asserted by `tests/test_artifact_hygiene.py`.

## Adding or changing features

1. Register names with `_register` or append to `FEATURE_NAMES` in order.
2. Emit the values in the same order (`extract_features`).
3. Bump `FEATURE_VERSION`.
4. Update tests that assert feature count/layout and artifact contracts.
5. Re-run the pipeline (cold, since the cache must be invalidated).
