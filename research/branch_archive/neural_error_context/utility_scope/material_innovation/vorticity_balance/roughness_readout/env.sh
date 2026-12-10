readout_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$readout_dir/../observed_roughness/env.sh" || return 1
source "$readout_dir/../boundary_transfer/env.sh" || return 1
export PYTHONPATH="$readout_dir:$PYTHONPATH"
