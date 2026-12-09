observation_support_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$observation_support_dir/../local_reference_utility/env.sh" || return 1
export PYTHONPATH="$observation_support_dir:$PYTHONPATH"
