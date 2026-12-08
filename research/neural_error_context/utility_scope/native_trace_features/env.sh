trace_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$trace_dir/../dynamic_state_context/env.sh" || return 1
export PYTHONPATH="$trace_dir:$PYTHONPATH"
