prospective_band_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$prospective_band_root/../residual_motion_objective/env.sh" || return 1
export PYTHONPATH="$prospective_band_root:$PYTHONPATH"
