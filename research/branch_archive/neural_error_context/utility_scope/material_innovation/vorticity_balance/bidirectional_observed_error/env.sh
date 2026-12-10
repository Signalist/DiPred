bidirectional_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$bidirectional_dir/../orthogonal_dynamics_after_span/env.sh" || return 1
export PYTHONPATH="$bidirectional_dir:$PYTHONPATH"
