# Harmonic Forward-Forward

Starter implementation for experimenting with harmonicity-based goodness in Geoff Hinton's Forward-Forward (FF) algorithm.

## What is included

- Layer-wise FF training scaffold for MNIST.
- Pluggable goodness functions:
  - `energy` (baseline FF)
  - `ratio_harmony`
  - `plomp_levelt`
  - `spectral`
  - `hybrid` (combined harmonic objective)
- Local FF loss with positive/negative passes and threshold.

## Quick start

```bash
uv run train_mnist.py --goodness hybrid --epochs 3
uv run pytest -q
```

## Notes

- This is intentionally compact and research-oriented, not a production training stack.
- Harmonic metrics interpret activation index as a frequency bin. For richer experiments, replace this with a learned or fixed frequency projection.
