fixed_phase_tangent_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$fixed_phase_tangent_dir/../fixed_blend_residual/env.sh" || return 1
export PYTHONPATH="$fixed_phase_tangent_dir:$PYTHONPATH"
