rank_state_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$rank_state_dir/../beyond_phase_innovations/env.sh" || return 1
export PYTHONPATH="$rank_state_dir:$rank_state_dir/../local_innovation_geometry:$PYTHONPATH"
