# Reproduce the episodic and condition calibration trials

Run from this directory with the project Python environment, existing source packs and frozen checkpoints.

```bash
source env.sh
python support_data.py
python fit_proposal.py
python fit_calibrator.py
python score_calibrator.py
python fit_calibrator.py --terminal-only
python score_calibrator.py --terminal --skip-plots
python fit_proposal.py --design interleaved
python fit_calibrator.py --design interleaved
python score_calibrator.py --design interleaved
python score_calibrator.py --design interleaved --terminal --skip-plots
python horizon_data.py
python fit_horizon.py
python score_horizon.py
python fit_horizon.py --scopes cylinder_high --seeds 7 109
python score_horizon.py --scopes cylinder_high --seeds 7 109 --skip-plots
python fit_robust.py
python score_robust.py
python diagnose_folds.py
python audit_issue.py
python verify.py
```

The gzip source snapshots correspond to the first blocked-fit run and its scoring code. The current scripts expose the same blocked protocol plus the interleaved comparison and the terminal diagnostic. The low-tail final proposal is fitted by the blocked command and reused byte-wise by the interleaved command.

Issue a registered candidate with a physical velocity input `[2,20,32,64]` or `[N,2,20,32,64]`.

```bash
python issue_calibrated.py observed.npy forecast.npy --method horizon --scope cylinder_high --seed 42
```
