fixed_blend_residual_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$fixed_blend_residual_dir/../native_query_reliability/env.sh" || return 1
export PYTHONPATH="$fixed_blend_residual_dir:$PYTHONPATH"
