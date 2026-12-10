matched_generator_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$matched_generator_dir/../directional_support_probe/env.sh" || return 1
export PYTHONPATH="$matched_generator_dir:$PYTHONPATH"
