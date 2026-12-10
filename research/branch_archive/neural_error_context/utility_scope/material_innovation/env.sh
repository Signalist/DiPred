material_innovation_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$material_innovation_root/../native_carrier/env.sh" || return 1
export PYTHONPATH="$material_innovation_root:$PYTHONPATH"
