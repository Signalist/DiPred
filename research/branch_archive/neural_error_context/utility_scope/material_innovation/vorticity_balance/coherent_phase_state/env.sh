coherent_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$coherent_dir/../broad_mixture_measured_coverage/env.sh" || return 1
export PYTHONPATH="$coherent_dir:$PYTHONPATH"
