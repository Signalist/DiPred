calibrated_transfer_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$calibrated_transfer_root/../correction_confidence/env.sh" || return 1
export PYTHONPATH="$calibrated_transfer_root:$PYTHONPATH"
