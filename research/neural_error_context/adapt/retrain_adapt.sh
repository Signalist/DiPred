#!/usr/bin/env bash
# Replay training in a separate checkout with the original frozen caches mounted.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$here"
source setup.sh
python fit_motion.py
python adapt_train.py --micro
python diagnostics.py
python fit_process.py
python fit_process.py --arms process process_noadapt --seeds 7 109
python fit_biv.py
python fit_biv.py --arms process process_noadapt --steps 3600 --tag _biv_long
python condition_probe.py --phases source_selection
python fit_credit.py --biv
python fit_credit.py --biv --arms credit credit_source --seeds 7 109
python anchor_probe.py
python fit_radius.py
python fit_variants.py
bash replay_adapt.sh
