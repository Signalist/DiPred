joint_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$joint_dir/../predictor_error_transfer/env.sh" || return 1
export PYTHONPATH="$joint_dir/../predictor_error_transfer:$PYTHONPATH"
