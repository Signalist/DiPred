measured_source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$measured_source_dir/../temporal_expert_calibration/env.sh" || return 1
export PYTHONPATH="$measured_source_dir:$PYTHONPATH"
