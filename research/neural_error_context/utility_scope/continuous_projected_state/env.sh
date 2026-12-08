continuous_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$continuous_dir/../projected_dynamic_state/env.sh" || return 1
export PYTHONPATH="$continuous_dir:$PYTHONPATH"
