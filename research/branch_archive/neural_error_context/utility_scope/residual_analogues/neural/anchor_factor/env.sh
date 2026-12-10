anchor_factor_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$anchor_factor_root/../frozen_transfer/env.sh" || return 1
export PYTHONPATH="$anchor_factor_root:$PYTHONPATH"
