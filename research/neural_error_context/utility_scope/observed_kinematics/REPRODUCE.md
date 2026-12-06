# Reproduce the kinematic and material-state experiments

Run from this directory with the existing registered caches, frozen weights and project Python environment enabled by the project script.

```bash
source env.sh
python kinematics_data.py
python fit_probe.py
python score_probe.py
python collect_results.py projection
python analyze_coverage.py
python run_material.py fit
python run_material.py score
python run_material.py fit --scope cylinder_high
python run_material.py score --scope cylinder_high
python collect_results.py material
python run_material.py fit --steps 1800 --dest material_budget_1800 --arms material eulerian reverse_material material_direct
python run_material.py score --steps 1800 --dest material_budget_1800 --arms material eulerian reverse_material material_direct
python collect_results.py budget
python memory_audit.py
python audit_material.py
python verify_bundle.py
```

The first material runner is archived as a gzip source snapshot. The current runner adds a separate output directory option for the matched extended budget. Checkpoint receipts remain beside archived weights.

One observed velocity window can be issued as follows. The input accepts arrays shaped `[2,20,32,64]` or `[N,2,20,32,64]`, in physical units.

```bash
python issue_material.py observed.npy forecast.npy material_all/material_42_1200.pt
```

The restricted projection probe accepts the same observed input format.

```bash
python issue_projection.py observed.npy forecast_projection.npy all/kinematic_42_1200.pt
```
