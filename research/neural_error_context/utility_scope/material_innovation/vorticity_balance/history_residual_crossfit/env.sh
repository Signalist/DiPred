crossfit_history_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$crossfit_history_root/../native_remaining_signal/env.sh" || return 1
export PYTHONPATH="$crossfit_history_root:$PYTHONPATH"
