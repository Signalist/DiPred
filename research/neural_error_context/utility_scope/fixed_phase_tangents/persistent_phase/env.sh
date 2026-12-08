persistent_phase_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$persistent_phase_dir/../env.sh" || return 1
export PYTHONPATH="$persistent_phase_dir:$persistent_phase_dir/..:$PYTHONPATH"
