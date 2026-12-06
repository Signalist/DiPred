# Reproduce signed transfer

Run from this directory with the registered project checkpoints and physical caches. The extraction verifies the original cache SHA and shared true target equality before forming causal covariates. It does not regenerate frozen forecasts. The source snapshots preserve the exact trainer and model hashes used at the original 900-step and intermediate runs.

```bash
source ../shadow_operator/env.sh
export PYTHONPATH="$PWD:$PWD/..:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python direction_data.py sim_validation sim_fit source_selection valid fit train
python probe_signed.py --output probe_final
python fit_signed.py
python score_alignment.py
for seed in 42 7 109; do
  python fit_signed.py --arms free history_free magnitude_free mispaired_free --seed "$seed" --steps 1800 --out neural_free || exit
done
python score_alignment.py --arms free history_free magnitude_free mispaired_free --seeds 42 7 109 --steps 1800 --out neural_free
python replay_signed.py
python analyze_alignment.py
python verify_issue.py
python verify_issue.py --out neural_free --arms free history_free --steps 1800
```

To issue a single physical forecast from a float32 NumPy array with shape `[2,20,32,64]`, run the command below.

```bash
python issue_alignment.py observed.npy forecast.npy neural_free/free_42_1800.pt
```

## Coordinate reflection

```bash
python fit_reflection.py
python verify_reflection.py
python verify_issue.py --out reflection --arms free history_free --steps 1800
python replay_signed.py --arms free history_free --seeds 42 --out reflection
python analyze_reflection.py
python verify_records.py
```
