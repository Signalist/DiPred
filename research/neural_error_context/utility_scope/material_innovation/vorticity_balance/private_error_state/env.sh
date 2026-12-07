private_error_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$private_error_dir/../physical_horizon_state/env.sh" || return 1
export PYTHONPATH="$private_error_dir:$PYTHONPATH"
