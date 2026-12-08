staged_phase_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$staged_phase_dir/../early_residual_transition/env.sh" || return 1
export PYTHONPATH="$staged_phase_dir:$PYTHONPATH"
