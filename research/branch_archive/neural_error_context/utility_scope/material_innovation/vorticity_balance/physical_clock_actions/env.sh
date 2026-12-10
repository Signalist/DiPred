clock_actions_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$clock_actions_dir/../observation_conditioned_grid/env.sh" || return 1
export PYTHONPATH="$clock_actions_dir:$PYTHONPATH"
