cadence_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$cadence_root/../spectral_phase_residual/env.sh" || return 1
export PYTHONPATH="$cadence_root:$cadence_root/../calibrated_transfer:$PYTHONPATH"
