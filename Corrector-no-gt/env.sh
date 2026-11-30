study_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1
if [[ -z "${DIPRED_SOURCE_ROOT:-}" ]]; then
  if [[ -f "$study_dir/../reliability/networks.py" ]]; then
    export DIPRED_SOURCE_ROOT="$(cd "$study_dir/.." && pwd)"
  else
    export DIPRED_SOURCE_ROOT="$study_dir/../Corrector"
  fi
fi
export PYTHONPATH="$DIPRED_SOURCE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ -d "$study_dir/../../OLD/REALPDE/WEN/FREE/runtime/py38" ]]; then
  export PYTHONPATH="$study_dir/../../OLD/REALPDE/WEN/FREE/runtime/py38:$PYTHONPATH"
fi
export MPLCONFIGDIR="$study_dir/.cache/mpl"
export CUDA_CACHE_PATH="$study_dir/.cache/cuda"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
ulimit -c 0
