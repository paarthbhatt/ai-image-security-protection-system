# Region Localisation and Segmentation

Image-level screening answers "is this image manipulated"; localisation answers
"where". The project reports both, because they are different tasks and the
second is much harder.

## Two localisers

### Tile-rescoring baseline (`src/localise.py`)

- Splits the image into overlapping tiles and scores each with the fitted
  image-level model.
- Uses an ELA reference map to break ties between flat and textured regions.
- Compares the resulting heatmap against ground-truth masks with Dice, IoU, and
  hit rate.
- On CASIA test it reaches **Dice 0.131 / hit rate 0.883**. The high hit rate
  with low Dice means it usually touches the forged region but covers far too
  much of the image.

### U-Net segmentation (`src/segmentation_unet.py`)

- Lightweight encoder-decoder with skip connections, 256×256 input.
- **7,763,041** trainable parameters.
- Predicts a continuous pixel-level tampering probability; threshold `0.3`.
- Trained on the same scene-grouped split as the detectors.

Held-out CASIA test:

| Metric | Value |
|---|---:|
| Tampered Dice | 0.2855 |
| Tampered IoU | 0.2026 |
| Authentic false-positive area | 0.3279 |

Zero-shot COVERAGE:

| Metric | Value |
|---|---:|
| Tampered Dice | 0.1929 |
| Tampered IoU | 0.1146 |
| Authentic false-positive area | 0.4001 |

## What these numbers mean

- The U-Net roughly doubles Dice over tile rescoring but is still far from a
  usable mask: it over-predicts tampered area, including on authentic images.
- False-positive area on authentic images is the honest failure mode to quote.
  A localiser that paints a third of every authentic image as tampered is not
  ready for casework.
- Zero-shot localisation degrades further, consistent with the image-level
  transfer result.

## Running it

```bash
.venv/bin/python src/segmentation_unet.py \
    --benchmark data/processed/benchmark_casia2.csv \
    --out reports/arms/segmentation_unet
```

Results are written to `reports/arms/segmentation_unet/segmentation_results.json`.

## Overlay in the web prototype

`app.py` renders the predicted probability map over the uploaded image with a
colour ramp, so the demonstration shows *where* the model reacted rather than
only a scalar risk. It is a visual aid, not evidence of tampering.

## Next work

- Train with a Dice/BCE combination rather than BCE alone.
- Add hard-negative authentic crops so the false-positive area falls.
- Evaluate at the operating point used by the image-level model instead of a
  standalone threshold.
