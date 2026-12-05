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
