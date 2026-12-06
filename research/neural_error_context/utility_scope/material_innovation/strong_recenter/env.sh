strong_recenter_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$strong_recenter_root/../env.sh" || return 1
export PYTHONPATH="$strong_recenter_root:$PYTHONPATH"
