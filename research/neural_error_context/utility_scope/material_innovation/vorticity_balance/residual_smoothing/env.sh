residual_smoothing_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$residual_smoothing_root/../matched_history_response/env.sh" || return 1
export PYTHONPATH="$residual_smoothing_root:$residual_smoothing_root/../matched_history_response:$residual_smoothing_root/../prospective_full_band:$PYTHONPATH"
