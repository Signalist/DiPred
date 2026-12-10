direction_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$direction_dir/../physical_clock_actions/env.sh" || return 1
export PYTHONPATH="$direction_dir:$PYTHONPATH"
