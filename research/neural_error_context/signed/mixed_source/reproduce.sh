#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../../setup.sh
python io_mixed.py fit source_selection sim_fit sim_validation
python fit_mixed.py original
python freeze_original.py
python original_cross.py
python score.py original
python check.py --stage original --tag original_signed_42_1500
python fit_mixed.py mixed
python lock.py first
python source_tables.py first
python score.py first
python mechanism.py first
python check.py
for population in original mixed; do
  python fit_mixed.py "$population" --arms plain_q plain_s orthogonal
done
python lock_controls.py
python score.py controls

python fit_mixed.py mixed --seeds 7 109 --arms xonly signed raw generic blend
python fit_mixed.py original --seeds 7 109 --arms signed
python lock.py data_rep
python source_tables.py data_rep
python score.py data_rep
python static.py
python source_intervals.py
python aggregate.py
python regime.py
python convex_bound.py
python freeze_priority.py three_seed_freeze.json mixed_signed_42_1500 mixed_xonly_42_1500 mixed_plain_s_42_1500 mixed_signed_7_1500 mixed_xonly_7_1500 mixed_signed_109_1500 mixed_xonly_109_1500 mixed_blend_42_1500
python fit_library.py
python freeze_priority.py library_freeze.json mixed_tenblend_42_1500 mixed_tenfield_42_1500
python score_library.py
python longer_budget.py
python finalize.py
