stage_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$stage_dir/../orthogonal_dynamics_after_span/env.sh" || return 1
export PYTHONPATH="$stage_dir:$PYTHONPATH"
