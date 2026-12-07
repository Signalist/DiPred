correspondence_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$correspondence_dir/../paired_physical_residual/env.sh" || return 1
export PYTHONPATH="$correspondence_dir:$PYTHONPATH"
