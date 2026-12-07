study_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$study_root/research/autoresearch_error_context/env.sh"
export PYTHONPATH="$study_root:$study_root/../Forecast/Runtime/.deps:$PYTHONPATH"
export DIPRED_DATA_ROOT="$(cd "$study_root/../.." && pwd)/OLD/REALPDE/realpdebench-competition/data/train_real"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
