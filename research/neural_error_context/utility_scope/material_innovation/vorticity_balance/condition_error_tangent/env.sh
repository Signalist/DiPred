condition_tangent_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$condition_tangent_root/../native_remaining_signal/env.sh" || return 1
export PYTHONPATH="$condition_tangent_root:$condition_tangent_root/../../../error_transition:$PYTHONPATH"
