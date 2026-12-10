local_reference_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$local_reference_dir/../native_reference_access/env.sh" || return 1
source "$local_reference_dir/../physical_clock_context/env.sh" || return 1
export PYTHONPATH="$local_reference_dir:$PYTHONPATH"
