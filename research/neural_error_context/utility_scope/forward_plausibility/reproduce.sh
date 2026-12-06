#!/usr/bin/env bash
set -euo pipefail
plaus_src="$(cd "$(dirname "$0")" && pwd)"
source "$plaus_src/env.sh"
case "${1:-verify}" in
    verify)
        cd "$plaus_src"
        python verify.py
        ;;
    retrain)
        plaus_work="$(mktemp -d "${TMPDIR:-/tmp}/dipred-plausibility.XXXXXXXX")"
        cp "$plaus_src"/*.py "$plaus_work/"
        cd "$plaus_work"
        export PYTHONPATH="$plaus_work:$PYTHONPATH"
        python fit_direction.py
        python local_energy.py
        python calibrate.py
        python score_field.py
        python power_test.py
        python local_check.py
        python audit_plaus.py
        python summarize_plaus.py
        python report.py
        python verify.py
        echo "$plaus_work"
        ;;
    *)
        echo 'Usage: bash reproduce.sh [verify|retrain]' >&2
        exit 2
        ;;
esac
