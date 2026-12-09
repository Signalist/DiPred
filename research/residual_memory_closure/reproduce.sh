#!/usr/bin/env bash
# Run from a separate checkout with a fresh results directory and intact predecessor data/weights.
set -euo pipefail
source research/temporal_residual/env.sh
pkg=research.residual_memory_closure
python -m "$pkg.integrity" source
python -m "$pkg.capacity"
python -m "$pkg.control"
python -m "$pkg.direct_train"
for task in short lttta; do
    python -m "$pkg.score" calibration "$task" direct --kinds FULL POOL --seeds 337 719 1301
    python -m "$pkg.score" calibration "$task" direct --kinds FULL --width 64
done
python -m "$pkg.sequence" unobserved --kinds RESET --pilot-snapshot
export DIPRED_MEMORY_MATCHED_UPDATES=65
python -m "$pkg.source_run" main
python -m "$pkg.legal_phase"
python -m "$pkg.phase_analysis"
python -m "$pkg.shrink_train"
for task in short lttta; do
    python -m "$pkg.score" calibration "$task" direct --kinds RLOW RSHRINK --seeds 337 719 1301
done
python -m "$pkg.source_run" controls
python -m "$pkg.fixed_replicates"
python -m "$pkg.audit" source
python -m "$pkg.analysis" source
python -m "$pkg.stability" --role fit --kinds REF CARRY260
python -m "$pkg.stability" --kinds CARRY260 RESET260 --seeds 337 719 1301
python -m "$pkg.lock"
python -m "$pkg.source_note"
python -m "$pkg.confirm"
python -m "$pkg.history"
python -m "$pkg.integrity" historical
python -m "$pkg.audit" final
python -m "$pkg.timing"
python -m "$pkg.analysis" final
python -m "$pkg.stability_analysis"
python -m "$pkg.figures"
python -m "$pkg.decisions"
