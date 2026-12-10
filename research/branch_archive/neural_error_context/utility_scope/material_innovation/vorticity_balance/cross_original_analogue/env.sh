analogue_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$analogue_dir/../observed_response_reliability/env.sh" || return 1
export PYTHONPATH="$analogue_dir:$PYTHONPATH"
