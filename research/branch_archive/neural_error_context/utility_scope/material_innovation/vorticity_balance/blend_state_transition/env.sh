transfer_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$transfer_dir/../blended_residual_edges/env.sh" || return 1
export PYTHONPATH="$transfer_dir/../blended_residual_edges:$PYTHONPATH"
