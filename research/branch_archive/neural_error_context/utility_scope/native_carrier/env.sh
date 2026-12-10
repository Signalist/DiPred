native_carrier_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$native_carrier_root/../frozen_tangent_residual/env.sh" || return 1
export PYTHONPATH="$native_carrier_root:$PYTHONPATH"
