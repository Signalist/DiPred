vorticity_balance_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$vorticity_balance_root/../controlled_transfer/env.sh" || return 1
export PYTHONPATH="$vorticity_balance_root:$PYTHONPATH"
