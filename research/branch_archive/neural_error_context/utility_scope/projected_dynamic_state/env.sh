projected_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$projected_dir/../source_relative_reliability/env.sh" || return 1
export PYTHONPATH="$projected_dir:$PYTHONPATH"
