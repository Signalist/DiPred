gradient_frame_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$gradient_frame_dir/../hidden_boundary_task/env.sh" || return 1
export PYTHONPATH="$gradient_frame_dir:$gradient_frame_dir/../hidden_boundary_task:$PYTHONPATH"
