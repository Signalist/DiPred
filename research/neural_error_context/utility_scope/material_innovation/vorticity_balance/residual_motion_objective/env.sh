residual_motion_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$residual_motion_root/../joint_lead_readout/env.sh" || return 1
export PYTHONPATH="$residual_motion_root:$PYTHONPATH"
