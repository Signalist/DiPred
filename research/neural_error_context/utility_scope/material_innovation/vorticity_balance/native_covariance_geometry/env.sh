covariance_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$covariance_root/../spectral_phase_residual/env.sh" || return 1
export PYTHONPATH="$covariance_root:$covariance_root/../spectral_phase_residual:$PYTHONPATH"
