spectral_phase_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$spectral_phase_root/../physical_support/env.sh" || return 1
export PYTHONPATH="$spectral_phase_root:$spectral_phase_root/../physical_support:$PYTHONPATH"
