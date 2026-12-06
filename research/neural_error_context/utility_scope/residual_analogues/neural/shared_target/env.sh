shared_target_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$shared_target_root/../measured_support/env.sh" || return 1
export PYTHONPATH="$shared_target_root:$shared_target_root/../measured_support:$PYTHONPATH"
