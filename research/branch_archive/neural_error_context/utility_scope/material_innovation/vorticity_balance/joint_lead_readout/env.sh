joint_lead_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$joint_lead_root/../lead_transition/env.sh" || return 1
export PYTHONPATH="$joint_lead_root:$PYTHONPATH"
