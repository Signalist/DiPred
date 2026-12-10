#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
python shadow_data.py
python e0.py
python train_shadow.py
python strong_anchor.py
python active_history.py
python active_history.py --strong
python mechanism.py
python mechanism.py --strong
python state_alignment.py
python state_alignment.py --strong
python freeze_plain.py
python score_shadow.py
python diagnostics.py
python audit_shadow.py
python descent.py
python descent.py --strong
python verify_shadow.py
