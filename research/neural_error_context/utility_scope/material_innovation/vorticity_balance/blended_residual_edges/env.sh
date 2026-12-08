edge_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$edge_dir/../frozen_anchor_residual/env.sh" || return 1
export PYTHONPATH="$edge_dir/../frozen_anchor_residual:$PYTHONPATH"
