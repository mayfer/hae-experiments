uv run overnight_harmonic_monitor.py     --output-dir final_output/overnight_run_01     --device auto     --epochs 100000     --max-minutes 600     --batch-size 100     --hidden-dims 1000 1000 1000     --goodness hybrid     --normalize-goodness     --target-mean 2.0     --target-std 1.0     --eval-every-epochs 1     --eval-batches 100000     --analysis-every-epochs 5     --analysis-every-minutes 30     --probe-size 10     --probe-seed 7     --num-workers 0



uv run python overnight_harmonic_monitor.py --invalid-digit-training --noise-training --low-freq-weight 0.05 --epochs 1000 --batch-size 100 --hidden-dims 1000 1000 1000 --output-dir final_output/low_freq_fft_run_03 --auto-resume yes --analysis-every-epochs 100
