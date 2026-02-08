# Invalid Digit Training for Harmonic Forward-Forward

## Motivation

Standard Forward-Forward training teaches the network to distinguish *correct labels* from *wrong labels* on real MNIST digits. The label is overlaid onto the first 10 pixels of the input.

Invalid digit training adds a **second objective**: teach the network to produce "good" harmonic signals for **any real digit** (regardless of label) and "bad" signals for **synthetic non-digit images**. This step uses NO label overlay — it's purely about image validity.

The hypothesis: if the network learns that real digit structure → harmonic activations, while corrupted/nonsense images → dissonant activations, it may develop richer internal representations that generalize better.

## Corruption Strategies

| Type | Weight | Method |
|------|--------|--------|
| `overlap` | 40% | Sum two random MNIST images, clamp to [0,1] |
| `flip` | 20% | Vertically flip a random MNIST image |
| `crop_shift` | 20% | Shift image 5–15px in random direction, zero-fill |
| `noise_patch` | 20% | Replace random 8×8–16×16 patch with uniform noise |

## Usage

### Training with invalid digits

```bash
# train_mnist.py
uv run python train_mnist.py --invalid-digit-training --epochs 10

# overnight monitor
uv run python overnight_harmonic_monitor.py --invalid-digit-training --epochs 50 --max-minutes 60
```

Optional: set a different threshold for the invalid-digit step:
```bash
uv run python train_mnist.py --invalid-digit-training --invalid-digit-threshold 1.5
```

### Exporting sample images

```bash
uv run python export_invalid_samples.py --output-dir invalid_samples --samples-per-type 8
```

This generates:
- `real_digits.png` — row of real MNIST digits
- `invalid_overlap.png`, `invalid_flip.png`, etc. — one file per corruption type
- `combined_grid.png` — all rows stacked (real on top, then each corruption type)

## Architecture

The second training step runs **after** the standard label-overlay step each batch:

1. **x_pos**: real MNIST images (no label overlay)
2. **x_neg**: corrupted images from `InvalidDigitGenerator`
3. Same `layer.train_step(h_pos, h_neg, opt, cfg)` — reused as-is

Separate metric accumulators track `inv_loss`, `inv_g_pos`, `inv_g_neg`.

## Files

- `src/ff_harmonic/invalid_digits.py` — `InvalidDigitGenerator` class
- `train_mnist.py` — `--invalid-digit-training` flag + second step
- `overnight_harmonic_monitor.py` — same + metrics in JSONL logs
- `export_invalid_samples.py` — visual inspection tool
- `tests/test_invalid_digits.py` — unit tests

## Results

*TODO: fill in after experiments*
