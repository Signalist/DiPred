phase_identification_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$phase_identification_root/../shared_target/env.sh" || return 1
export PYTHONPATH="$phase_identification_root:$PYTHONPATH"
