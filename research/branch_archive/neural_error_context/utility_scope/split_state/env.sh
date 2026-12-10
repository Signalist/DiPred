split_state_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$split_state_dir/../scalar_residual/env.sh" || return 1
export PYTHONPATH="$split_state_dir:$PYTHONPATH"
