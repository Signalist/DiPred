numerical_density_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$numerical_density_dir/../source_window_density/env.sh" || return 1
export PYTHONPATH="$numerical_density_dir:$numerical_density_dir/../training_window_factor:$numerical_density_dir/../cross_cadence_state:$numerical_density_dir/../calibrated_transfer:$PYTHONPATH"
