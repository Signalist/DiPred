physical_support_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$physical_support_root/../residual_smoothing/env.sh" || return 1
export PYTHONPATH="$physical_support_root:$physical_support_root/../residual_smoothing:$PYTHONPATH"
