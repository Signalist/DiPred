transfer_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$transfer_root/../../../material_innovation/controlled_transfer/env.sh" || return 1
source "$transfer_root/../../env.sh" || return 1
export PYTHONPATH="$transfer_root:$transfer_root/..:$PYTHONPATH"
