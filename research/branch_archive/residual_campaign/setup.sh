campaign_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
campaign_repo="$(cd "$campaign_here/../.." && pwd)"
campaign_study="${DIPRED_CORRECTOR_DIR:-$campaign_repo/Corrector-no-gt}"
if [[ ! -f "$campaign_study/flow.py" && -f "$campaign_repo/../flow.py" ]]; then
    campaign_study="$(cd "$campaign_repo/.." && pwd)"
fi
source "$campaign_study/env.sh" || return 1
export PYTHONPATH="$campaign_study:$PYTHONPATH"
for dependency in residual_state_20x20 observed_wake_modes local_error_source signed_error_dynamics local_wave_crossings reference_error_states full_field_context residual_joint_law conditional_residual_transport; do
    export PYTHONPATH="$campaign_here/../$dependency:$PYTHONPATH"
done
