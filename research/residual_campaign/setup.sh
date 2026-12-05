campaign_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$campaign_here/../../../env.sh"
export PYTHONPATH="$campaign_here/../../..:$PYTHONPATH"
for dependency in residual_state_20x20 observed_wake_modes local_error_source signed_error_dynamics local_wave_crossings reference_error_states full_field_context residual_joint_law conditional_residual_transport; do
    export PYTHONPATH="$campaign_here/../$dependency:$PYTHONPATH"
done
