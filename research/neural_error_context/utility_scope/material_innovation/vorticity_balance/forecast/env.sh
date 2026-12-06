vorticity_forecast_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$vorticity_forecast_root/../env.sh" || return 1
source "$vorticity_forecast_root/../../../residual_analogues/neural/blend_residual/env.sh" || return 1
export PYTHONPATH="$vorticity_forecast_root:$PYTHONPATH"
