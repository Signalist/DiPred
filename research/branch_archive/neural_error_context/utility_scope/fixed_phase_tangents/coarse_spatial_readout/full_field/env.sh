field_state_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$field_state_dir/../env.sh" || return 1
export PYTHONPATH="$field_state_dir:$field_state_dir/..:$PYTHONPATH"
