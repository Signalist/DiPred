conditional_temporal_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$conditional_temporal_dir/../measured_direction_identification/env.sh" || return 1
export PYTHONPATH="$conditional_temporal_dir:$PYTHONPATH"
