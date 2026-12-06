error_transition_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$error_transition_root/../projected_hindcast_phase/env.sh" || return 1
export PYTHONPATH="$error_transition_root:$PYTHONPATH"
