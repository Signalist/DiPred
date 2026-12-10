blend_residual_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$blend_residual_root/../anchor_factor/env.sh" || return 1
export PYTHONPATH="$blend_residual_root:$blend_residual_root/../anchor_factor:$PYTHONPATH"
