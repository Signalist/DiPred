member_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$member_dir/../rayleigh_source_coverage/env.sh" || return 1
export PYTHONPATH="$member_dir:$PYTHONPATH"
