prefix_direction_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$prefix_direction_dir/../terminal_window_state/env.sh" || return 1
export PYTHONPATH="$prefix_direction_dir:$PYTHONPATH"
