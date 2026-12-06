components_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$components_root/../measured_support/env.sh" || return 1
export PYTHONPATH="$components_root:$PYTHONPATH"
