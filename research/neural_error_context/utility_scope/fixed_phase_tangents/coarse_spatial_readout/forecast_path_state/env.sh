forecast_path_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$forecast_path_dir/../native_reference_access/env.sh" || return 1
export PYTHONPATH="$forecast_path_dir:$PYTHONPATH"
