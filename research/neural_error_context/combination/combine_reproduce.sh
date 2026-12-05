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
    python scalar_counter.py matched
    python extended_score.py matched "${old[@]}"
    python combine_audit.py matched
    python combine_timing.py
    python timing_extended.py matched
    python audit_anchor_state.py orig
    python refute_old.py orig
    ;;
  multi)
    python multi_combine.py multi
    python dense_combine.py multi
    python weighted_twelve.py multi
    python scalar_counter.py multi
    python extended_score.py multi sim_validation "${old[@]}"
    python combine_audit.py multi
    python timing_extended.py multi
    ;;
  *) echo "Choose original or multi" >&2; exit 2 ;;
esac
python combine_receipt.py
