dynamics_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$dynamics_dir/../observed_error_diagonal/env.sh" || return 1
export PYTHONPATH="$dynamics_dir:$PYTHONPATH"
