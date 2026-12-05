#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$here"
source setup.sh
# To reproduce the 18,000 supervised outer updates use a separate checkout and pass --train.
if [[ ${1:-} == --train ]]; then
  python decoder_probe.py --arms q q_internal q_mismatch x_only x_internal x_mismatch --seeds 42
  python decoder_probe.py --arms x_only x_internal x_mismatch --seeds 7 109
fi
python decoder_partial.py
python decoder_condition.py
python decoder_batch_check.py
python decoder_eval.py --final
python decoder_cost.py
