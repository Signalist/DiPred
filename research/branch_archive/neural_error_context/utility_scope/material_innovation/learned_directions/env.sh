learned_directions_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$learned_directions_root/../env.sh" || return 1
export PYTHONPATH="$learned_directions_root:$PYTHONPATH"
