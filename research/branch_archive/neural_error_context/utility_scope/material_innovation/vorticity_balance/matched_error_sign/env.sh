matched_sign_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$matched_sign_root/../condition_error_tangent/env.sh" || return 1
export PYTHONPATH="$matched_sign_root:$PYTHONPATH"
