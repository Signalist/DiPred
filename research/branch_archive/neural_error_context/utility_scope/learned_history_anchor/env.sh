history_anchor_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$history_anchor_dir/../staged_blend_state/env.sh" || return 1
export PYTHONPATH="$history_anchor_dir:$PYTHONPATH"
