rotating_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$rotating_root/../spectral_phase_residual/env.sh" || return 1
export PYTHONPATH="$rotating_root:$PYTHONPATH"
