observed_error_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$observed_error_dir/../source_coverage_state/env.sh" || return 1
export PYTHONPATH="$observed_error_dir:$observed_error_dir/../source_coverage_state:$PYTHONPATH"
