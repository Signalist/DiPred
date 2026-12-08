#!/usr/bin/env bash
# Run from repository root, after sourcing research/temporal_residual/env.sh.
set -euo pipefail
pkg=research.residual_autoresearch
run() { local mod="$1"; shift; python -m "$pkg.$mod" "$@"; }
phase="${1:-verify}"
seeds=(271 811 1601)
states=(S-LT S-LR S-NT S-NR S-D)
joints=(J-T J-F J-R J-G J-C)
views=(V-NULL V-DEF V-OVER V-FULL)
poles=(F-FIR F-POLE)
case "$phase" in
  verify)
    python -c 'from research.residual_autoresearch.lock import verify; print(verify()["selected"])'
    ;;
  source)
    if [[ -e research/residual_autoresearch/results/lock.json ]]; then
        echo "Use a separate checkout with the published results moved to a backup for a fresh source run." >&2
        exit 1
    fi
    run record; run baseline; run references
    run state_train --steps 400
    run oracle calibration --steps 400
    run state_train --steps 1000 --seeds "${seeds[@]}"
    for s in "${seeds[@]}"; do run oracle calibration --steps 1000 --seed "$s"; done
    run evaluate calibration --tasks short --kinds "${states[@]}" --steps 1000
    run evaluate calibration --tasks short --kinds S-NR S-D --steps 1000 --seeds 811 1601
    run anchor; run innovation; run inertia
    run joint --steps 180 --kinds "${joints[@]}"
    run joint --steps 180 --kinds J-Z
    run joint --steps 180 --kinds J-F --seeds 811 1601
    run joint --steps 520 --kinds J-F J-R J-G --seeds "${seeds[@]}"
    run counter
    run evaluate calibration --tasks unobserved --kinds "${joints[@]}" J-Z --steps 180
    run evaluate calibration --tasks unobserved --kinds J-F --steps 180 --seeds 811 1601
    run evaluate calibration --tasks unobserved --kinds J-F J-R J-G --steps 520 --seeds "${seeds[@]}"
    run measured --steps 500
    run evaluate calibration --tasks short lttta --kinds W-MIX W-WARP --steps 500
    run measured --steps 1400 --seeds "${seeds[@]}"
    run evaluate calibration --tasks short lttta --kinds W-MIX W-WARP --steps 1400 --seeds "${seeds[@]}"
    for steps in 700 1400; do
        active=(271)
        if [[ "$steps" == 1400 ]]; then active=("${seeds[@]}"); fi
        run staggered_train --steps "$steps" --seeds "${active[@]}"
        run evaluate calibration --tasks lttta --kinds "${views[@]}" --steps "$steps" --seeds "${active[@]}"
        run pole_train --steps "$steps" --seeds "${active[@]}"
        run evaluate calibration --tasks short lttta --kinds "${poles[@]}" --steps "$steps" --seeds "${active[@]}"
    done
    run memory_train --seeds "${seeds[@]}"
    run evaluate calibration --tasks unobserved --steps 850 --kinds M-ANCH M-CURRENT --seeds "${seeds[@]}"
    run memory_diagnostic; run replay; run audit source; run lock
    ;;
  confirm)
    run confirm test cylinder
    for r in test cylinder; do
        for s in "${seeds[@]}"; do run oracle "$r" --steps 1000 --seed "$s"; done
    done
    run audit final; run timing; run inputs
    ;;
  tables)
    run analysis; run primary; run mechanisms; run evidence; run decisions; run figures; run inventory
    ;;
  *) echo 'Expected verify, source, confirm or tables.' >&2; exit 2 ;;
esac
