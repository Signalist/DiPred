prefix_adaptation_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$prefix_adaptation_root/../relative_hindcast/env.sh" || return 1
export PYTHONPATH="$prefix_adaptation_root:$PYTHONPATH"
