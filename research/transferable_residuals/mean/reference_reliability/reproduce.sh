#!/usr/bin/env bash
# Run on a CUDA host with the repository's frozen DiPred assets and issued caches.
set -euo pipefail
cd "$(dirname "$0")"
source ../../setup.sh
python train_rel.py --arms risk free plain global --steps 1800
python train_rel.py --arms risk free --seeds 43 44 --steps 1800
python train_rel.py --arms history population --steps 1800
python freeze_rel.py
python evaluate_rel.py --family base
python checks_rel.py
python train_rel.py --arms trend trend_free trend_plain --steps 1800
python trend_decision.py --advance
python train_rel.py --arms hist_clean --steps 1800
python lock_child.py trend
python evaluate_rel.py --family trend
python simple_references.py
python train_anchor.py
python lock_child.py anchor
python evaluate_rel.py --family anchor
python train_phase.py
python phase_decision.py --advance
python evaluate_rel.py --family phase
python train_rel.py --arms trend_hist_direct --steps 1800
python history_decision.py
python evaluate_rel.py --family history
python source_intervention.py
python family_checks.py
python summarize_rel.py
