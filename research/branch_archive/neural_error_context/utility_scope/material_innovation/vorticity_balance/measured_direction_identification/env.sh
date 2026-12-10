measured_direction_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$measured_direction_dir/../measured_source_transfer/env.sh" || return 1
export PYTHONPATH="$measured_direction_dir:$PYTHONPATH"
