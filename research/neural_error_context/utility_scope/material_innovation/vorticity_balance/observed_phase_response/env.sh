phase_response_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$phase_response_dir/../blend_momentum_interaction/env.sh" || return 1
export PYTHONPATH="$phase_response_dir/../blend_momentum_interaction:$PYTHONPATH"
