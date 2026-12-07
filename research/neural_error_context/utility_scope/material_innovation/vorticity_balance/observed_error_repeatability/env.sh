repeatability_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$repeatability_dir/../excitation_coverage/env.sh" || return 1
export PYTHONPATH="$repeatability_dir:$PYTHONPATH"
