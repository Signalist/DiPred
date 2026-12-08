staged_utility_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$staged_utility_dir/../staged_native_phase/env.sh" || return 1
export PYTHONPATH="$staged_utility_dir:$PYTHONPATH"
