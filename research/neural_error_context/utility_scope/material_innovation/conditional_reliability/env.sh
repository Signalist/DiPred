conditional_reliability_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$conditional_reliability_root/../env.sh" || return 1
export PYTHONPATH="$conditional_reliability_root:$PYTHONPATH"
