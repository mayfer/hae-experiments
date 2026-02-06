# Benchmark Runbook

## Repository State

- Source commit used for these runs: `abff337`
- Source modifications after that commit: none
- Current uncommitted files from this benchmarking pass: `benchmarks/`

## External Baseline Repo

- Cloned baseline: `https://github.com/loeweX/Forward-Forward.git`
- Clone path used during execution: `/tmp/loeweX-ff`
- No code modifications were made inside that cloned baseline repo.

## Commands Run

### loeweX single-run (10 epochs, seed 42, CPU)

```bash
uv run --with torch --with torchvision --with hydra-core --with omegaconf \
  python -m main device=cpu training.epochs=10 training.final_test=true training.val_idx=-1
```

### loeweX 5-seed run (CPU, 10 epochs)

```bash
for s in 1 2 3 4 5; do
  uv run --with torch --with torchvision --with hydra-core --with omegaconf \
    python -m main device=cpu seed=$s training.epochs=10 training.final_test=true training.val_idx=-1 \
    > /tmp/ff-bench/loeweX/seed${s}.log 2>&1
done
```

### Our model: energy (normalized) 5-seed run

```bash
for s in 1 2 3 4 5; do
  uv run train_mnist.py \
    --goodness energy \
    --normalize-goodness --target-mean 2.0 --target-std 1.0 \
    --epochs 10 --eval-batches 100000 \
    --batch-size 100 --hidden-dims 1000 1000 1000 \
    --seed $s --num-workers 0 --no-tqdm \
    > /tmp/ff-bench/ours-energy/seed${s}.log 2>&1
done
```

### Our model: hybrid harmonic (normalized) 5-seed run

```bash
for s in 1 2 3 4 5; do
  uv run train_mnist.py \
    --goodness hybrid \
    --normalize-goodness --target-mean 2.0 --target-std 1.0 \
    --epochs 10 --eval-batches 100000 \
    --batch-size 100 --hidden-dims 1000 1000 1000 \
    --seed $s --num-workers 0 --no-tqdm \
    > /tmp/ff-bench/ours-hybrid/seed${s}.log 2>&1
done
```

## Artifact Paths (copied into repo)

- `benchmarks/ff-bench/loeweX/`
- `benchmarks/ff-bench/ours-energy/`
- `benchmarks/ff-bench/ours-hybrid/`
- `benchmarks/loeweX-hydra-logs/`

