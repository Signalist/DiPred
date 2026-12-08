innovation_coordinate_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$innovation_coordinate_dir/../physical_support_age/env.sh" || return 1
export PYTHONPATH="$innovation_coordinate_dir/../physical_support_age:$PYTHONPATH"
