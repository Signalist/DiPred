# Competitive-centre direction and transfer experiments

Run from this directory using the archived physical caches and project environment.

```bash
source ../observed_kinematics/env.sh
python score_directions.py
python readout_data.py
python fit_readout.py
python score_readout.py
for seed in 7 109; do
  python fit_readout.py --centers strong_state --seed "$seed" || exit
  python score_readout.py --centers strong_state --seed "$seed" || exit
done
python analyze_replication.py
python diagnose_sign.py
python audit_issue.py
python verify_trial.py
```

The selected checkpoints can be used with a physical velocity observation in a NumPy file. Arrays may be shaped `[2,20,32,64]` or `[N,2,20,32,64]`.

```bash
python issue_readout.py observed.npy forecast.npy fit_all/strong_state_aligned_42_1200.pt
```
