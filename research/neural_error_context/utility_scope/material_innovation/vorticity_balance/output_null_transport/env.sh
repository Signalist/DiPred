null_work_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$null_work_dir/../prefix_direction_transfer/env.sh" || return 1
export PYTHONPATH="$null_work_dir:$PYTHONPATH"
