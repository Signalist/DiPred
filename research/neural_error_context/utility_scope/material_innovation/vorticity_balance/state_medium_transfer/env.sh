state_medium_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$state_medium_dir/../private_error_state/env.sh" || return 1
export PYTHONPATH="$state_medium_dir:$PYTHONPATH"
