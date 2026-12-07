initial_state_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$initial_state_dir/../conditional_temporal_coupling/env.sh" || return 1
export PYTHONPATH="$initial_state_dir:$PYTHONPATH"
