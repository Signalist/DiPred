window_state_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$window_state_dir/../expanded_support_factorial/env.sh" || return 1
export PYTHONPATH="$window_state_dir:$PYTHONPATH"
