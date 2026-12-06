flow_frame_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$flow_frame_root/../phase_identification/env.sh" || return 1
export PYTHONPATH="$flow_frame_root:$PYTHONPATH"
