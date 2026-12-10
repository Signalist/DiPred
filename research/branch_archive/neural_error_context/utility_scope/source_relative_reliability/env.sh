relative_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$relative_dir/../rayleigh_member_extension/env.sh" || return 1
export PYTHONPATH="$relative_dir:$PYTHONPATH"
