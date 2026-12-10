ridge_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$ridge_root/../independent_cylinder/env.sh" || return 1
export PYTHONPATH="$ridge_root:$PYTHONPATH"
