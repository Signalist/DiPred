lead_transition_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$lead_transition_root/../target_aligned_support/env.sh" || return 1
export PYTHONPATH="$lead_transition_root:$PYTHONPATH"
