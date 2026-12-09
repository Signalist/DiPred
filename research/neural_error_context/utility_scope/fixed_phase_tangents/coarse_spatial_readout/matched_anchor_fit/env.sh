matched_anchor_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$matched_anchor_dir/../full_field/env.sh" || return 1
export PYTHONPATH="$matched_anchor_dir:$PYTHONPATH"
