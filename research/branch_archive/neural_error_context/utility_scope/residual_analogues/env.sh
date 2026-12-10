analogue_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$analogue_root/../material_innovation/learned_directions/env.sh" || return 1
export PYTHONPATH="$analogue_root:$PYTHONPATH"
