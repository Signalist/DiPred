actual_predictor_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$actual_predictor_dir/../observed_residual_coordinates/env.sh" || return 1
export PYTHONPATH="$actual_predictor_dir:$PYTHONPATH"
