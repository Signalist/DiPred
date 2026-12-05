#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
source ../shadow_operator/env.sh
export PYTHONPATH="$(pwd)/..:$PYTHONPATH"
case "${1:-check}" in
  prepare)
    python expanded.py
    python issued.py fit sim_fit source_selection sim_validation train valid
    ;;
  train)
    for track in wake expanded; do
      python fit_reverse.py "$track"
      python ordinary.py "$track" --arms affine direct
      python train_repair.py "$track" --arms signed power history library persistence mismatch raw
    done
    python ordinary.py expanded --arms hist_affine
    python train_repair.py expanded --arms signed power raw history --seeds 7 109
    python intervention.py
    python fit_spatial.py
    python fit_spatial.py --arms signed absolute none drift --seeds 7 109
    python fit_spatial.py --arms signed absolute none drift --steps 2400
    ;;
  check)
    python audit_reverse.py
    python gradient_precision.py
    python issue_cost.py
    ;;
  development)
    python score_observer.py source_selection sim_validation valid well_confirmation well_replication seoul convection
    python report_reverse.py
    ;;
  frozen)
    python freeze_new.py
    for role in ntnu meshgraphnets; do python fresh_score.py "$role"; done
    python compare_hashes.py
    for role in ntnu meshgraphnets; do python facility_summary.py "$role"; done
    ;;
  *) exit 2 ;;
esac
