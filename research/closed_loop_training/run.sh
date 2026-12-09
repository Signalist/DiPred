#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
source research/ordered_feedback/env.sh
study=research.closed_loop_training
run() { local entry="$1"; shift; python -m "$study.$entry" "$@"; }

case "${1:-help}" in
  verify)
    run verify
    run inventory
    run check_stream
    run check_live
    run measure_half
    ;;
  train)
    run verify
    run train
    run train --anchor affine --regimes offline stop
    run train --anchor affine --regimes stop --kinds direct --no-action
    run train --kinds direct --regimes stop --no-action
    run train --kinds inverse direct --regimes stop --spatial
    run train --wide --steps 144 --kinds direct --seeds 42 7 109
    run train --wide --steps 144 --kinds inverse --regimes full --seeds 42 7 109
    run train --wide --steps 144 --kinds direct --regimes full --no-action --seeds 42 7 109
    run train --wide --steps 144 --kinds raw --regimes offline --seeds 42 7 109
    run train --anchor stack --wide --steps 144 --kinds inverse direct --regimes offline --seeds 42 7 109
    run train --anchor stack --wide --steps 144 --kinds direct --regimes offline --no-action --seeds 42 7 109
    run coverage
    run train --wide --kinds direct --steps 20000 --budget-seconds 15
    run train --wide --steps 96 --horizon 3 --kinds direct --seeds 42 7 109
    run cold_budget
    run prefix_probe
    run diagnostics
    run coherent
    run overlap
    run staggered fit
    run b_substeps fit
    run shared_offset fit
    ;;
  evaluate)
    for shard in core follow h3 cold stack affine affineab; do
      run lock "$shard"
      run score --shard "$shard"
    done
    run staggered evaluate
    run b_substeps evaluate
    run shared_offset evaluate
    ;;
  trace)
    run failure_trace
    ;;
  report)
    run summarize
    run figures
    ;;
  *)
    echo 'Usage: bash research/closed_loop_training/run.sh {verify|train|evaluate|report|trace}'
    ;;
esac
