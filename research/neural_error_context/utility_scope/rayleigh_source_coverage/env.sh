coverage_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$coverage_dir/../native_conditional_sensitivity/env.sh" || return 1
export PYTHONPATH="$coverage_dir:$PYTHONPATH"
