# Reproduce direction adaptation

Use the registered physical caches and the existing frozen history checkpoints. Run the commands from this directory. The first screening fit and its archived source snapshots share the original unconstrained model. The checked-out trainer adds the constrained arms while preserving the screened branches. Fit and report the registered scores at the same validation batch size. The receipts under each run identify selected weights from the original execution.

The verifier checks the archived results and hashes against the existing repository dependencies. A complete training run also needs the registered local physical cache and GPU. The timing receipt covers a diagnostic issue call on the local device.

```bash
source ../shadow_operator/env.sh
export PYTHONPATH="$PWD:$PWD/../residual_state:$PWD/../signed_transfer:$PWD/..:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python episode_data.py sim_validation source_selection valid sim_fit fit train
python oracle_direction.py
python run_adaptation.py
python score_adaptation.py
python replay_adaptation.py
python audit_adaptation.py
python run_adaptation.py --arms directed_matrix directed_scalar --out constrained
python score_adaptation.py --arms directed_matrix directed_scalar --out constrained
for family in numerical_cylinder numerical_fsi; do
  python run_adaptation.py --holdout "$family" --arms adapt_matrix adapt_scalar adapt_amortized adapt_displaced --out "held_$family" || exit
  python score_adaptation.py --holdout "$family" --arms adapt_matrix adapt_scalar adapt_amortized adapt_displaced --out "held_$family" || exit
done
python validation_response.py fit
python validation_response.py score
python validation_response.py replay
python sample_count_control.py
python condition_control.py
python summarize_adaptation.py
python verify_records.py
```

The independent inference takes a finite float32 NumPy array of physical velocity, shaped `[2,20,32,64]` or `[N,2,20,32,64]`. Keep the model identity receipt beside its checkpoint.

```bash
python issue_adaptation.py observed.npy forecast.npy screen/adapt_matrix_42_1800.pt
```
