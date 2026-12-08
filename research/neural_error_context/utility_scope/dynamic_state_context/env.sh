sequence_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$sequence_dir/../conditional_observed_context/env.sh" || return 1
export PYTHONPATH="$sequence_dir:$PYTHONPATH"
