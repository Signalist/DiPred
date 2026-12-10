lead_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$lead_root/../vorticity_phase/phase_env.sh" || return 1
export PYTHONPATH="$lead_root:$PYTHONPATH"
