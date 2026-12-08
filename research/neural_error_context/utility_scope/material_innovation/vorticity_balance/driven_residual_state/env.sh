driven_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$driven_dir/../blended_residual_edges/env.sh" || return 1
export PYTHONPATH="$driven_dir/../blended_residual_edges:$driven_dir/../blend_state_transition:$PYTHONPATH"
