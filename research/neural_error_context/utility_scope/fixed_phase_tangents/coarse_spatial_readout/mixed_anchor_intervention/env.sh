mixed_anchor_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$mixed_anchor_dir/../mixed_clock_transfer/env.sh" || return 1
export PYTHONPATH="$mixed_anchor_dir:$PYTHONPATH"
