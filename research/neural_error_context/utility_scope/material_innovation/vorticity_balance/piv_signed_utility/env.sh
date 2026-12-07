utility_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$utility_dir/../expanded_piv/env.sh" || return 1
export PYTHONPATH="$utility_dir:$PYTHONPATH"
