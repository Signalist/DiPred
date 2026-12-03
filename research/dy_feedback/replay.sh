#!/usr/bin/env bash
set -euo pipefail
: "${DIPRED_DATA_ROOT:?Set the RealPDEBench train_real directory}"
export DY_PRIOR="${DY_PRIOR:-.cache/dy-feedback-prior}"
export DY_FEEDBACK_OUT="${DY_FEEDBACK_OUT:-.cache/dy-feedback-replay}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
mkdir -p "$DY_PRIOR" "$DY_FEEDBACK_OUT"
if ! test -f "$DY_PRIOR/formal/109/stage-B.pt"; then
    tar -xzf research/dy_residual/results/models.tar.gz -C "$DY_PRIOR"
fi
python -m research.dy_residual.train prepare "$DY_PRIOR"
python -m research.dy_feedback.rounds
python -m research.dy_feedback.train pilot 42 A-teacher A-self B-each B-single
for seed in 42 7 109; do
    python -m research.dy_feedback.train formal "$seed" A-teacher A-self B-each B-single
done
if python -c 'from research.dy_feedback.score import joint_eligible; raise SystemExit(0 if joint_eligible() else 1)'; then
    for seed in 42 7 109; do python -m research.dy_feedback.train formal "$seed" B-each-joint; done
fi
python -m research.dy_feedback.state_diagnostic
python -m research.dy_feedback.score freeze
python -c 'import os; from pathlib import Path; from research.dy_residual.data import prepare; prepare(Path(os.environ["DY_PRIOR"]), Path(os.environ["DIPRED_DATA_ROOT"]), "assessment", "cuda")'
python -m research.dy_feedback.score score
python -m research.dy_feedback.cost
python -m research.dy_feedback.analyze
python -m research.dy_feedback.verify
