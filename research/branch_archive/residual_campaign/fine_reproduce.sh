#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source fine_env.sh
python -u fine_train.py
python -u fine_train.py --arms fine coarse physical --seeds 42 7 109 --steps 2400 --tag _long
python -u fine_train.py --arms fine_time physical_time coarse_time --steps 1800
python -u fine_train.py --arms probe_joint probe_detached --steps 1200
python -u fine_train.py --arms aware_physical aware_fine aware_coarse --steps 1600
python -u fine_train.py --arms static --steps 1200
python -u fine_checks.py --micro
python -u fine_checks.py --tag _long
python -u fine_eval.py --arms fine coarse physical --roles source_selection --suffix _screen_source
python -u fine_eval.py --suffix _screen
python -u fine_eval.py --arms fine_time physical_time coarse_time --suffix _time
python -u fine_eval.py --arms fine contrast probe_joint probe_detached --suffix _probe
python -u fine_eval.py --seeds 42 7 109 --arms fine coarse physical --tag _long --suffix _long
python -u fine_eval.py --arms aware_physical aware_fine aware_coarse fine static --suffix _audit
python -u fine_phase.py
python -u fine_stage_overlap.py
python -u fine_cost.py
python -u fine_tables.py
