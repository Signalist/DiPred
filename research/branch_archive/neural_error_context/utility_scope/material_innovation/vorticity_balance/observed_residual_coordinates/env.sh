observed_coordinate_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$observed_coordinate_dir/../conditional_expert_risk/env.sh" || return 1
export PYTHONPATH="$observed_coordinate_dir:$PYTHONPATH"
