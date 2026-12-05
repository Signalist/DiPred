#!/usr/bin/env bash
set -euo pipefail
phase_src="$(cd "$(dirname "$0")" && pwd)"
source "$phase_src/env.sh"
case "${1:-verify}" in
    verify)
        cd "$phase_src"
        python package_check.py
        ;;
    retrain)
        # An isolated throwaway run preserves all released files and source-frozen facilities.
        phase_work="$(mktemp -d "${TMPDIR:-/tmp}/dipred-phase-rerun.XXXXXXXX")"
        cp "$phase_src"/*.py "$phase_work/"
        cd "$phase_work"
        export PYTHONPATH="$phase_work:$PYTHONPATH"
        python train_phase.py
        python train_clock.py --arms time time_history
        python train_phase.py --arms warp direct --steps 1800
        python paired.py
        python train_phase.py --arms warp --seeds 7 109
        python clock_controls.py
        python lock_heads.py
        python diagnostics.py
        python audit_phase.py
        python timing_mechanism.py
        python verify_numerics.py
        python score_phase.py
        python confirm.py
        python package_check.py
        echo "$phase_work"
        ;;
    *)
        echo "Usage: bash reproduce.sh [verify|retrain]" >&2
        exit 2
        ;;
esac
