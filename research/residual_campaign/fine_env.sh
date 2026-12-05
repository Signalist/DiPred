fine_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
fine_study=${DIPRED_STUDY_ROOT:-"$fine_dir/../../.."}
source "$fine_study/env.sh"
fine_parent=${DIPRED_PRIOR_RESEARCH:-"$fine_dir/.."}
if [[ ! -f "$fine_parent/reference_error_states/common.py" ]]; then
    fine_parent="$fine_study/DiPred-observed-wake-modes/research"
fi
if [[ ! -f "$fine_parent/reference_error_states/common.py" ]]; then
    echo 'Set DIPRED_PRIOR_RESEARCH to the checkout containing research/reference_error_states.' >&2
    return 1
fi
for package in residual_state_20x20 observed_wake_modes local_error_source signed_error_dynamics local_wave_crossings reference_error_states full_field_context residual_joint_law conditional_residual_transport; do
    export PYTHONPATH="$fine_parent/$package:$PYTHONPATH"
done
export PYTHONPATH="$fine_study:$PYTHONPATH"
