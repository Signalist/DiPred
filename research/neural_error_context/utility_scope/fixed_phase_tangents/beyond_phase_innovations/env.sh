phase_innovation_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$phase_innovation_dir/../../mixed_piv_state/measured_archive_env.sh" || return 1
source "$phase_innovation_dir/../env.sh" || return 1
phase_innovation_scope="$(cd "$phase_innovation_dir/../.." && pwd)"
export PYTHONPATH="$phase_innovation_dir:$phase_innovation_scope/differential_residual:$phase_innovation_scope/material_innovation/vorticity_balance:$PYTHONPATH"
