clock_context_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$clock_context_dir/../residual_tendency/env.sh" || return 1
export PYTHONPATH="$clock_context_dir:$PYTHONPATH"
