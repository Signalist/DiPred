component_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$component_dir/../numerical_window_density/env.sh" || return 1
export PYTHONPATH="$component_dir:$component_dir/../anchor_coordinate:$PYTHONPATH"
