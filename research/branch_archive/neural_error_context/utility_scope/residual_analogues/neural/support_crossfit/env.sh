crossfit_support_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$crossfit_support_root/../flow_frame/env.sh" || return 1
export PYTHONPATH="$crossfit_support_root:$PYTHONPATH"
