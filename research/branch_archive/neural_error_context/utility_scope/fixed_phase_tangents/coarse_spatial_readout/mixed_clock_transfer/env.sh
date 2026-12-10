mixed_clock_transfer_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$mixed_clock_transfer_dir/../residual_tendency/env.sh" || return 1
export PYTHONPATH="$mixed_clock_transfer_dir:$PYTHONPATH"
