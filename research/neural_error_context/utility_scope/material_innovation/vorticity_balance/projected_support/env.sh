projected_support_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$projected_support_dir/../actual_predictor_transfer/env.sh" || return 1
export PYTHONPATH="$projected_support_dir:$PYTHONPATH"
