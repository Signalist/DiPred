#!/usr/bin/env bash
set -eo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here"
source combine_env.sh
set -u
track="${1:-original}"
old=(source_selection confirm reserve foil settings paired)
case "$track" in
  original)
    python combine_data.py
    for obj in fforma stack constants; do python combine_fit.py "$obj"; done
    python combine_score.py "${old[@]}"
    python combine_checks.py
    python combine_audit.py original
    python dense_combine.py orig stress
    python multi_combine.py matched
    python weighted_twelve.py matched
    python online_calibration.py matched
    python scalar_counter.py matched
    python extended_score.py matched "${old[@]}"
    python combine_audit.py matched
    python combine_timing.py
    python check_fast.py matched
    python fast_score.py matched "${old[@]}"
    python timing_extended.py matched
    python audit_anchor_state.py orig
    python refute_old.py orig
    ;;
  multi)
    python multi_combine.py multi
    python dense_combine.py multi
    python weighted_twelve.py multi --seeds 42 43 44
    python online_calibration.py multi
    python scalar_counter.py multi
    python extended_score.py multi sim_validation "${old[@]}"
    python combine_audit.py multi
    python check_fast.py multi
    python fast_score.py multi source_selection sim_validation confirm reserve foil settings paired
    python exact_budget.py --seeds 42 7 109
    python report_exact.py replicated source_selection sim_validation confirm reserve foil settings paired --seeds 42 7 109 43 44
    python independent_stats.py
    python hull_audit.py source_selection sim_validation confirm reserve foil settings paired
    python smooth_refuter.py multi
    python score_projection_control.py source_selection sim_validation confirm reserve foil settings paired
    python coefficient_opportunity.py
    python timing_extended.py multi
    ;;
  *) echo "Choose original or multi" >&2; exit 2 ;;
esac
python combine_receipt.py
