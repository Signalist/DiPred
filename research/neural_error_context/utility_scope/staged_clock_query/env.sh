staged_clock_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$staged_clock_dir/../staged_source_coverage/env.sh" || return 1
export PYTHONPATH="$staged_clock_dir:$PYTHONPATH"
