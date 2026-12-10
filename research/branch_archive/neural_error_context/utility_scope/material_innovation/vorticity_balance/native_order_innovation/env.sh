native_order_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$native_order_dir/../observed_error_repeatability/env.sh" || return 1
export PYTHONPATH="$native_order_dir:$PYTHONPATH"
