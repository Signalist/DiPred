#!/usr/bin/env bash
set -euo pipefail
risk_src="$(cd "$(dirname "$0")" && pwd)"
source "$risk_src/env.sh"
case "${1:-verify}" in
    verify)
        cd "$risk_src"
        python verify.py
        ;;
    retrain)
        risk_work="$(mktemp -d "${TMPDIR:-/tmp}/dipred-risk-rerun.XXXXXXXX")"
        cp "$risk_src"/*.py "$risk_work/"
        export PYTHONPATH="$risk_work:$PYTHONPATH"
        export DIPRED_RISK_CACHE="$risk_work/cache"
        cd "$risk_work"
        python risk_data.py
        python risk_train.py --route issued --folds all
        python risk_train.py --route issued --folds all --arms full_legacy hist_legacy
        python risk_train.py --route clean --folds all
        python risk_train.py --route clean --folds shear_flow rayleigh_benard numerical_fsi --seeds 42 7 109
        for risk_seed in 42 7 109; do
            python risk_score.py --route clean --scope rotations --seed "$risk_seed"
        done
        python risk_score.py --route clean --scope all
        python risk_score.py --route issued --scope all
        python risk_score.py --route issued --scope legacy
        python audit.py
        python objective_audit.py
        python summarize.py
        python mixing.py
        python explain.py
        python report.py
        python verify.py --cache
        echo "$risk_work"
        ;;
    *)
        echo 'Usage: bash reproduce.sh [verify|retrain]' >&2
        exit 2
        ;;
esac
