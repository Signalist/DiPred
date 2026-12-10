credit_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$credit_dir/../coverage_capacity/env.sh" || return 1
export PYTHONPATH="$credit_dir:$PYTHONPATH"
