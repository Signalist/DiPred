near_full_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$near_full_dir/../hidden_fresh_support/env.sh" || return 1
export PYTHONPATH="$near_full_dir:$PYTHONPATH"
