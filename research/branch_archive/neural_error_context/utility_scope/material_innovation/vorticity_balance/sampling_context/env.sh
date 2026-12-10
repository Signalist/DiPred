cylinder_sampling_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$cylinder_sampling_root/../residual_state/env.sh" || return 1
export PYTHONPATH="$cylinder_sampling_root:$PYTHONPATH"
