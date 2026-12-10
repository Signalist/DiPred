projected_phase_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$projected_phase_root/../activity_transitions/activity_env.sh" || return 1
export PYTHONPATH="$projected_phase_root:$PYTHONPATH"
