#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD:$PWD/../Forecast/Runtime/.deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1
out=research/simpleres_regression/results
mkdir -p .cache/simpleres-regression "$out"
run_module() {
  python -m "research.simpleres_regression.$1" 2>&1 | tee "$out/$2.log"
}
run_module history history
run_module corr corr
run_module state_replay state-replay
run_module study fit
run_module stages stage
run_module extended extended
run_module matched matched
run_module track_control controls
run_module evaluate evaluate
run_module coverage coverage
run_module diagnose diagnose
run_module summarize summary
run_module audit audit
run_module verify verification
run_module factorial factorial
run_module architecture architecture
run_module contrasts contrasts
