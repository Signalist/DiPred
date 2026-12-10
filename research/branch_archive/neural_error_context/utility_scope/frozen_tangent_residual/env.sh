isolated_tangent_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$isolated_tangent_root/../error_transition/env.sh" || return 1
export PYTHONPATH="$isolated_tangent_root:$PYTHONPATH"
