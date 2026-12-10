# Reproduction

Run in this directory after sourcing `../controls/controls_env.sh`. Local numerical caches are regenerable; checked-in identity JSON records the data, base weights, source code and moment digests. No previously unopened panel is an accepted loader role.

```bash
python prepare_credit.py fit sim_fit source_selection sim_validation
python train_credit.py native1 extra1 native4 --modes raw power signed
python train_credit.py extra4 history4 space1 time1 --modes signed
python train_credit.py native1 --modes signed power --seeds 7 109
python train_credit.py extra1 --modes signed --seeds 7 109
python static_credit.py
python audit_e0.py
python score_credit.py --freeze source_selection sim_validation --extra native1:signed:7 native1:signed:109 native1:power:7 native1:power:109 extra1:signed:7 extra1:signed:109
python prepare_credit.py well_confirmation well_replication seoul convection
python score_credit.py well_confirmation well_replication seoul convection --extra native1:signed:7 native1:signed:109 native1:power:7 native1:power:109 extra1:signed:7 extra1:signed:109
python locality_decomp.py
python sign_shift.py
python summarize_credit.py
python plot_credit.py
python cost_credit.py
```

```python
from issue_credit import LocalIssue
from history_issue import HistoryLocalIssue
full = LocalIssue(kinds=['native1'], modes=['signed'], seeds=[42])
prediction = full(x,b,v)['native1_signed_42']
history = HistoryLocalIssue(kinds=['extra1'])
historical_prediction = history(x)['extra1_signed_42']
```

Inputs represent physical velocity fields, axes batch × 2 × 20 × 32 × 64, on CUDA. The outputs have the same shape. File-level measurements are in `*_file.csv.gz`, per-window and twenty-lead records in `*_predictions.csv.gz`, and per-tile observed error alignment and predicted/oracle coefficients in `*_coefficient_audit.csv.gz`. The latter are retrospective diagnostics. All point weights and the source-only static coefficients are pinned in `credit_freeze.json`. The packaged 5:2 graphics use all 20 actual values in `credit_curves.csv`.
