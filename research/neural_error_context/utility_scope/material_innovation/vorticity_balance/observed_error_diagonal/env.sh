diagonal_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$diagonal_dir/../supervised_residual_state/env.sh" || return 1
export PYTHONPATH="$diagonal_dir:$PYTHONPATH"
