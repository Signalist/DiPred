anchor_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$anchor_dir/../orthogonal_dynamics_after_span/env.sh" || return 1
export PYTHONPATH="$anchor_dir/../physical_medium_alignment:$anchor_dir/../spatial_scale_residual:$anchor_dir/../actuation_state:$anchor_dir/../bidirectional_observed_error:$PYTHONPATH"
