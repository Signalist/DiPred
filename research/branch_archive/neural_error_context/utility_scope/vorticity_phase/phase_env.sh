phase_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$phase_root/../physical_clock/env.sh" || return 1
export PYTHONPATH="$phase_root:$PYTHONPATH"
