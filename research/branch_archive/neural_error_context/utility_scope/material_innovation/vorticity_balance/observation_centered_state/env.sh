centered_state_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$centered_state_dir/../common_innovation_target/env.sh" || return 1
export PYTHONPATH="$centered_state_dir/../common_innovation_target:$PYTHONPATH"
