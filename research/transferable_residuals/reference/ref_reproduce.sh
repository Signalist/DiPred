#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ref_env.sh
python ref_train.py --micro
python ref_law.py
python ref_train.py --arms law_defect kinematic
python ref_law_probe.py
python ref_gauge_probe.py
python ref_train.py --arms normraw gauge gauge_amp
python ref_retrieval_probe.py
python ref_preq_probe.py
python ref_train.py --arms proxy_state proxy_physical
python ref_boundary.py
python ref_train.py --arms boundary_law boundary_raw boundary_last boundary_energy
python ref_train.py --arms boundary_law boundary_raw --schedule direct --tag _nominal
python ref_train.py --arms boundary_law boundary_raw --seeds 7 109 --schedule direct --tag _nominal
python ref_train.py --arms boundary_frame boundary_last boundary_energy --schedule direct --tag _nominal
python ref_train.py --arms boundary_law boundary_raw --schedule direct --tag _long --steps 4800
python ref_train.py --arms boundary_affine boundary_cov boundary_afflast --schedule direct --tag _nominal
python ref_eval.py --arms residual aug response direct_y history_y --roles source_selection --suffix _screen_source --initial-families
python ref_eval.py --arms residual aug response direct_y history_y law_defect kinematic normraw gauge gauge_amp proxy_state proxy_physical --suffix _first --initial-families
for seed in 42 7 109; do
    python ref_eval.py --arms boundary_law boundary_raw --tag _nominal --suffix _nominal --seed "$seed"
done
python ref_symmetry.py
python ref_eval.py --arms boundary_law boundary_raw boundary_affine boundary_cov boundary_afflast boundary_last boundary_energy boundary_frame --tag _nominal --suffix _controls
python ref_eval.py --arms boundary_law boundary_raw --tag _long --suffix _long
python ref_cost.py --arms boundary_law boundary_raw boundary_affine boundary_energy --tag _nominal
