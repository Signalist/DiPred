scalar_residual_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$scalar_residual_dir/../learned_history_anchor/env.sh" || return 1
export PYTHONPATH="$scalar_residual_dir:$PYTHONPATH"
