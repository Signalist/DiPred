blend_state_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$blend_state_dir/../staged_clock_query/env.sh" || return 1
export PYTHONPATH="$blend_state_dir:$PYTHONPATH"
