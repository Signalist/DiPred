independent_cylinder_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$independent_cylinder_root/../prospective_full_band/env.sh" || return 1
export PYTHONPATH="$independent_cylinder_root:$independent_cylinder_root/../native_query_timing:$PYTHONPATH"
