stage_innovation_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$stage_innovation_root/../fine_detail/env.sh" || return 1
export PYTHONPATH="$stage_innovation_root:$PYTHONPATH"
