context_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$context_dir/../native_phase_transfer/env.sh" || return 1
export PYTHONPATH="$context_dir:$context_dir/../native_phase_transfer:$PYTHONPATH"
