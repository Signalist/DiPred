staged_coverage_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$staged_coverage_dir/../staged_action_utility/env.sh" || return 1
export PYTHONPATH="$staged_coverage_dir:$PYTHONPATH"
