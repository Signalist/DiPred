phase_error_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$phase_error_dir/../bidirectional_observed_error/env.sh" || return 1
export PYTHONPATH="$phase_error_dir:$PYTHONPATH"
