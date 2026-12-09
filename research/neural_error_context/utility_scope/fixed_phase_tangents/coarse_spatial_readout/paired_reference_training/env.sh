paired_reference_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$paired_reference_dir/../coverage_capacity/env.sh" || return 1
export PYTHONPATH="$paired_reference_dir:$PYTHONPATH"
