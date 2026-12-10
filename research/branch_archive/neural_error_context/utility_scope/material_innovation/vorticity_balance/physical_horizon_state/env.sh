physical_horizon_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$physical_horizon_dir/../measured_initial_state/env.sh" || return 1
export PYTHONPATH="$physical_horizon_dir:$PYTHONPATH"
