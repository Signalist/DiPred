directional_support_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$directional_support_dir/../observation_support_transfer/env.sh" || return 1
export PYTHONPATH="$directional_support_dir:$PYTHONPATH"
