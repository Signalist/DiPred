scope_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$scope_dir/shadow_operator/env.sh" || return 1
export PYTHONPATH="$scope_dir/observed_kinematics:$scope_dir:$scope_dir/cadence_train:$scope_dir/residual_state:$scope_dir/signed_transfer:$scope_dir/direction_adaptation:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
