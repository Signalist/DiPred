hodge_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$hodge_root/../spectral_phase_residual/env.sh" || return 1
export PYTHONPATH="$hodge_root:$hodge_root/../spectral_phase_residual:$PYTHONPATH"
