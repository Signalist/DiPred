response_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$response_dir/../coherent_phase_state/env.sh" || return 1
export PYTHONPATH="$response_dir:$PYTHONPATH"
