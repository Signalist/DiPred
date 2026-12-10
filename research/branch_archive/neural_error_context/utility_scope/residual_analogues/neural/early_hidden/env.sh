early_hidden_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$early_hidden_root/../stage_innovation/env.sh" || return 1
export PYTHONPATH="$early_hidden_root:$PYTHONPATH"
