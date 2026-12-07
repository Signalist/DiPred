temporal_expert_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$temporal_expert_dir/../window_state_observability/env.sh" || return 1
export PYTHONPATH="$temporal_expert_dir:$PYTHONPATH"
