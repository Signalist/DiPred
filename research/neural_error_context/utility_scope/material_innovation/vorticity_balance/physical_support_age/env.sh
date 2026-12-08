age_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$age_dir/../driven_residual_state/env.sh" || return 1
export PYTHONPATH="$age_dir/../driven_residual_state:$PYTHONPATH"
