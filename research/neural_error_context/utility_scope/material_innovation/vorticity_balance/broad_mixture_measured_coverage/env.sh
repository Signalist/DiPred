broad_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$broad_dir/../strong_mixture_measured_coverage/env.sh" || return 1
export PYTHONPATH="$broad_dir:$PYTHONPATH"
