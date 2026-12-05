# Source from the root of the residual-joint-law checkout.
regional_root="$(git rev-parse --show-toplevel)"
regional_study="$regional_root/research/regional_transfer"
if [ -z "${DIPRED_CORRECTOR_ROOT:-}" ]; then
    export DIPRED_CORRECTOR_ROOT="$regional_root/Corrector-no-gt"
fi
if [ -z "${DIPRED_SOURCE_ROOT:-}" ]; then
    export DIPRED_SOURCE_ROOT="$regional_root"
fi
source "$DIPRED_CORRECTOR_ROOT/env.sh"
export PYTHONPATH="$regional_study:$regional_root/research/residual_joint_law:$regional_root/research/full_field_context:$regional_root/research/reference_error_states:$regional_root/research/local_wave_crossings:$regional_root/research/signed_error_dynamics:$regional_root/research/local_error_source:$regional_root/research/observed_wake_modes:$regional_root/research/residual_state_20x20:$DIPRED_CORRECTOR_ROOT:$PYTHONPATH"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
