# Source from the DiPred repository root.
export PYTHONPATH="$PWD:$PWD/../Forecast/Runtime/.deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$PWD/.cache/temporal_residual/mpl"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
