conditioned_grid_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$conditioned_grid_dir/../projected_decoder_ceiling/env.sh" || return 1
export PYTHONPATH="$conditioned_grid_dir:$PYTHONPATH"
