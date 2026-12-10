response_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$response_dir/../native_trace_features/env.sh" || return 1
export PYTHONPATH="$response_dir:$PYTHONPATH"
