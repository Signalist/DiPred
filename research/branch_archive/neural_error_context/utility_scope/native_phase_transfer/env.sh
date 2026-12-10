native_phase_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$native_phase_dir/../activity_transitions/activity_env.sh" || return 1
export PYTHONPATH="$native_phase_dir:$PYTHONPATH"
