relative_hindcast_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$relative_hindcast_root/../reference_exposure_factorial/env.sh" || return 1
export PYTHONPATH="$relative_hindcast_root:$PYTHONPATH"
