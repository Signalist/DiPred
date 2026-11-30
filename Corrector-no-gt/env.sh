study_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$study_dir/../../OLD/REALPDE/WEN/FREE/runtime/py38:$study_dir/../Corrector${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="$study_dir/.cache/mpl"
export CUDA_CACHE_PATH="$study_dir/.cache/cuda"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
ulimit -c 0
