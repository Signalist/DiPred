frozen_temporal_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$frozen_temporal_dir/../observed_gradient_frame/env.sh" || return 1
export PYTHONPATH="$frozen_temporal_dir:$frozen_temporal_dir/../observed_gradient_frame:$frozen_temporal_dir/../hidden_boundary_task:$PYTHONPATH"
