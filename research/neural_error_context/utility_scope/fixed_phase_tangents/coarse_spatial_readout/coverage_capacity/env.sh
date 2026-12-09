coverage_capacity_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$coverage_capacity_dir/../full_field/env.sh" || return 1
export PYTHONPATH="$coverage_capacity_dir:$PYTHONPATH"
