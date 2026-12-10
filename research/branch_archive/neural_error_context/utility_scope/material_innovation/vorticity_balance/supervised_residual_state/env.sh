supervised_state_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$supervised_state_dir/../observed_direction_dictionary/env.sh" || return 1
export PYTHONPATH="$supervised_state_dir:$PYTHONPATH"
