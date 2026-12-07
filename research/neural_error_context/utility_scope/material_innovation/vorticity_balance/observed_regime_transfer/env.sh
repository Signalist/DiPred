regime_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$regime_dir/../released_point_context/env.sh" || return 1
export PYTHONPATH="$regime_dir:$PYTHONPATH"
