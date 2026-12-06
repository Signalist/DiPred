target_support_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$target_support_root/../prefix_adaptation/env.sh" || return 1
export PYTHONPATH="$target_support_root:$PYTHONPATH"
