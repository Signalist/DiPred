coverage_path="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$coverage_path/../learned_forecast_phase_error/env.sh" || return 1
export PYTHONPATH="$coverage_path:$PYTHONPATH:$coverage_path/../source_window_density"
