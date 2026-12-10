family_transfer_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$family_transfer_root/../error_transition/env.sh" || return 1
export PYTHONPATH="$family_transfer_root:$PYTHONPATH"
