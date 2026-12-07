conditional_native_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$conditional_native_root/../clock_view_transfer/env.sh" || return 1
export PYTHONPATH="$conditional_native_root:$PYTHONPATH"
