coordinate_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$coordinate_dir/../piv_signed_utility/env.sh" || return 1
export PYTHONPATH="$coordinate_dir:$PYTHONPATH"
