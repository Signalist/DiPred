bottleneck_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$bottleneck_root/../spectral_phase_residual/env.sh" || return 1
export PYTHONPATH="$bottleneck_root:$bottleneck_root/../spectral_phase_residual:$PYTHONPATH"
