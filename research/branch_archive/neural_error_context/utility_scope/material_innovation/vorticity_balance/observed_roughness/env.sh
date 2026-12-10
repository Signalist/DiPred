roughness_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$roughness_dir/../cross_cadence_state/env.sh" || return 1
export PYTHONPATH="$roughness_dir:$PYTHONPATH"
