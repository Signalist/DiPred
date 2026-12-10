early_transition_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$early_transition_dir/../continuous_projected_state/env.sh" || return 1
export PYTHONPATH="$early_transition_dir:$PYTHONPATH"
