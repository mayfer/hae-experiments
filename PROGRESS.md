# Progress Log

## Scope
Applied harmonicity-based goodness to a Forward-Forward (FF) MNIST setup, compared against a standard energy-goodness baseline and the `loeweX/Forward-Forward` reference implementation, then added audio/analysis tooling and overnight training workflow.

## Implemented
- FF harmonic goodness variants in `src/ff_harmonic/goodness.py`:
  - `ratio_harmony`
  - `plomp_levelt`
  - `spectral`
  - `hybrid`
- FF training scaffold in `train_mnist.py`:
  - layer-wise local training
  - positive/negative label-overlay data
  - test-time label sweep inference
- UV-native setup (`pyproject.toml`) and UV run flow.
- Harmonic sample exporter (`export_harmonic_audio_samples.py`) producing:
  - image + audio + raw activation JSON per sample.
- Checkpoint-based exporter (`export_audio_from_checkpoint.py`) to generate samples from latest run checkpoint.
- Overnight monitor (`overnight_harmonic_monitor.py`) with:
  - MPS auto-selection
  - epoch/time-limited training
  - periodic eval + periodic harmonicity probe analysis
  - JSONL metrics + per-analysis snapshots + checkpoints
  - auto-resume support (`--auto-resume ask|yes|no`).

## Benchmarking Performed

### Reference Baseline: loeweX repo
- Repo cloned to `/tmp/loeweX-ff`
- Baseline command (CPU, 10 epochs) run successfully.
- 5-seed benchmark logs saved to:
  - `benchmarks/ff-bench/loeweX/seed*.log`

### Our model (same broad regime: MNIST, 10 epochs, 1000x3 hidden)
- Energy baseline (normalized goodness):
  - logs: `benchmarks/ff-bench/ours-energy/seed*.log`
- Harmonic hybrid (normalized goodness):
  - logs: `benchmarks/ff-bench/ours-hybrid/seed*.log`

## Results Summary (Epoch 10 Test Accuracy, 5 seeds)

Parsed from `benchmarks/ff-bench/*/seed*.log`:

- `loeweX`:
  - seeds: `97.40, 97.29, 97.49, 97.69, 97.56`
  - mean: `97.486`
  - std: `0.152`
  - min/max: `97.29 / 97.69`

- `ours-energy`:
  - seeds: `96.98, 96.40, 96.79, 96.70, 96.93`
  - mean: `96.760`
  - std: `0.230`
  - min/max: `96.40 / 96.98`

- `ours-hybrid`:
  - seeds: `97.53, 97.40, 97.21, 97.34, 97.29`
  - mean: `97.354`
  - std: `0.121`
  - min/max: `97.21 / 97.53`

Comparative view:
- `ours-hybrid` > `ours-energy` by `+0.594` points mean.
- `loeweX` > `ours-hybrid` by `+0.132` points mean.

## Why Early Results Looked Wacky
- Early runs were not apples-to-apples (different model/training settings and short/incomplete eval).
- First normalization attempt normalized pos/neg goodness independently, which distorted separation behavior.
- After switching to **joint pos/neg normalization** and matching stronger baseline settings, results stabilized.

## Audio + Harmonicity Analysis
- Generated sample artifacts in:
  - `final_output/harmonic_audio/`
  - includes 10 `good` + 10 `bad`, each with `.png`, `.wav`, `.json`.
- Harmonicity reports:
  - `final_output/harmonic_audio/harmonicity_report.json`
  - `final_output/harmonic_audio/harmonicity_report_binspace.json`
- Key bin-space finding:
  - good samples are more harmonic than bad samples on objective-aligned metrics (e.g., ratio-distance and template-correlation, 10/10 pairwise wins).

## Overnight / Long-Run Workflow
- Runner:
  - `overnight_harmonic_monitor.py`
- Outputs:
  - `run_config.json`
  - `epoch_metrics.jsonl`
  - `harmonicity_summary.jsonl`
  - `analysis_snapshots/analysis_epoch_XXXX.json`
  - `checkpoints/model_epoch_XXXX.pt`, `checkpoints/model_final.pt`
- Resume behavior:
  - on launch, if checkpoints exist, prompts to resume by default (`--auto-resume ask`).

