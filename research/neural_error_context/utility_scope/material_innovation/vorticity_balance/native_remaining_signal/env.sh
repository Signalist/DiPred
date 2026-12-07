native_remaining_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$native_remaining_root/../conditional_native_scale/env.sh" || return 1
export PYTHONPATH="$native_remaining_root:$PYTHONPATH"
