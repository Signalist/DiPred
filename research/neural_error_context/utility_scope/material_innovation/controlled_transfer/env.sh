controlled_transfer_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$controlled_transfer_root/../env.sh" || return 1
export PYTHONPATH="$controlled_transfer_root:$PYTHONPATH"
