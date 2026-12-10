cylinder_confidence_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$cylinder_confidence_root/../residual_state/env.sh" || return 1
export PYTHONPATH="$cylinder_confidence_root:$PYTHONPATH"
