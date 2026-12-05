shadow_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$shadow_dir/../controls/controls_env.sh" || return 1
export PYTHONPATH="$shadow_dir:$PYTHONPATH"
