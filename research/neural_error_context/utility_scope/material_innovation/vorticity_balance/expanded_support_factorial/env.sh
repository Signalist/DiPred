expanded_support_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$expanded_support_dir/../native_order_innovation/env.sh" || return 1
export PYTHONPATH="$expanded_support_dir:$PYTHONPATH"
