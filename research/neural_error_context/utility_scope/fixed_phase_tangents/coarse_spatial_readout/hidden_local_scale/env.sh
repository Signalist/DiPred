local_scale_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$local_scale_dir/../hidden_boundary_task/env.sh" || return 1
export PYTHONPATH="$local_scale_dir/../hidden_boundary_task:$local_scale_dir/../observation_support_transfer:$PYTHONPATH"
