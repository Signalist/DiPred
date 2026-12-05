#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ../../transferable_residuals/setup.sh
python data_src.py
python fit_signed.py --steps 900 --seeds 42
python source_lock.py e1
python score_signed.py e1_freeze.json
python verify_issue.py e1_freeze.json
python fit_signed.py --steps 1800 --arms signed raw square mispair --seeds 42 7 109
python fit_signed.py --steps 1800 --arms xonly gate_only direct --seeds 42
python source_lock.py e2
python score_signed.py e2_freeze.json
python verify_issue.py e2_freeze.json
python proxy.py --steps 1500
python fit_signed.py --steps 1200 --arms proxy_signed proxy_raw proxy_square proxy_mispair proxy_direct proxy_blend proxy_xonly
python source_lock.py a2
python score_signed.py a2_freeze.json
python verify_issue.py a2_freeze.json
python support_transfer.py
python perturb_support.py
python moving_probe.py
python spatial_probe.py
python summarize.py
