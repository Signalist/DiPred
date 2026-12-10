spatial_eval_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$spatial_eval_dir/../shadow_operator/env.sh" || return 1
export PYTHONPATH="$spatial_eval_dir/../reverse_observer:$spatial_eval_dir/../reverse_review:$spatial_eval_dir/..:$spatial_eval_dir/../cohorts:$PYTHONPATH"
