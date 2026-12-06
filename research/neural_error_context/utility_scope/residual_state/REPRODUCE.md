# Reproduce the residual-state experiment

Run from this directory with the registered DiPred, source cache and prior history checkpoints. The native-derived diagnostic tensors and input-velocity masks come from the already issued source records. Adjacent training identity receipts are required for the standalone inference to verify the checkpoint and the chosen frozen center.

```bash
source ../shadow_operator/env.sh
export PYTHONPATH="$PWD:$PWD/../signed_transfer:$PWD/..:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2

python run_state.py fit --arms state_direct state_carry history_direct history_carry
python run_state.py score --arms state_direct state_carry history_direct history_carry
python measure_memory.py
python verify_state.py

mkdir -p replicate
cp screen/*_42_1800.pt screen/*_42_1800_*.json screen/*_42_1800_*.csv.gz screen/*_42_1800_*.csv replicate/
python run_state.py fit --arms state_fixed history_fixed --out replicate
python run_state.py fit --seeds 7 109 --out replicate
python run_state.py score --seeds 42 7 109 --out replicate
python run_state.py replay --seeds 42 7 109 --out replicate
python measure_memory.py --out replicate --arms state_carry state_direct --seeds 42 7 109
python verify_state.py --out replicate --arms state_carry state_fixed history_fixed

python strong_center.py prepare
python strong_center.py fit
python strong_center.py score
python verify_state.py --out strong_pilot --strong
mkdir -p strong_replicate
cp strong_pilot/*_42_1800.pt strong_pilot/*_42_1800_*.json strong_pilot/*_42_1800_*.csv.gz strong_pilot/*_42_1800_*.csv strong_replicate/
python strong_center.py fit --arms state_fixed history_fixed --out strong_replicate
python strong_center.py fit --arms state_direct state_carry history_direct history_carry state_fixed history_fixed --seeds 7 109 --out strong_replicate
python strong_center.py score --arms state_direct state_carry history_direct history_carry state_fixed history_fixed --seeds 42 7 109 --out strong_replicate
python replay_strong.py
python measure_memory.py --out strong_replicate --strong --arms state_carry state_direct --seeds 42 7 109
python verify_state.py --out strong_replicate --strong --arms state_carry state_fixed history_carry
python diagnose_transfer.py

python - <<'PY'
from causal_state import HERE, ATTRIBUTION_ARMS
from strong_center import fit, score
out = HERE / "strong_ablation"
fit(out, [42, 7, 109], 1800, ATTRIBUTION_ARMS)
score(out, [42, 7, 109], 1800, ATTRIBUTION_ARMS)
PY
python analyze_attribution.py
python analyze_state.py screen replicate strong_pilot strong_replicate
python verify_state_records.py
```

The inference input is a physical, float32 NumPy array shaped `[2,20,32,64]` or `[N,2,20,32,64]`. The corresponding state identity receipt must be in the same directory as the checkpoint.

```bash
python issue_state.py observed.npy forecast.npy strong_replicate/state_carry_42_1800.pt
```
