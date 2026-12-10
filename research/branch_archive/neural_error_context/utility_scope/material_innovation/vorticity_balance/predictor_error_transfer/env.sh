predictor_error_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$predictor_error_dir/../observed_phase_response/env.sh" || return 1
export PYTHONPATH="$predictor_error_dir/../observed_phase_response:$PYTHONPATH"
