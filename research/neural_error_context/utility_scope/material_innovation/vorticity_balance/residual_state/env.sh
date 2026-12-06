cylinder_state_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$cylinder_state_root/../forecast/env.sh" || return 1
export PYTHONPATH="$cylinder_state_root:$PYTHONPATH"
