# Source anywhere in a full DiPred checkout. The two overrides also support sparse worktrees.
coupled_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
coupled_root="$(cd "$coupled_here/../.." && pwd)"
coupled_research="${DIPRED_RESEARCH_DIR:-$coupled_root/research}"
coupled_study="${DIPRED_CORRECTOR_DIR:-$coupled_root/Corrector-no-gt}"
if [[ ! -f "$coupled_study/flow.py" && -f "$coupled_root/../flow.py" ]]; then
    coupled_study="$(cd "$coupled_root/.." && pwd)"
fi
if [[ ! -r "$coupled_research/conditional_residual_transport/queries.py" || ! -r "$coupled_study/env.sh" ]]; then
    echo "Expected research/conditional_residual_transport and Corrector-no-gt/env.sh. For a sparse checkout set DIPRED_RESEARCH_DIR and DIPRED_CORRECTOR_DIR to the installed study paths." >&2
    return 1
fi
source "$coupled_study/env.sh"
export PYTHONPATH="$coupled_study:$PYTHONPATH"
for coupled_module in residual_state_20x20 observed_wake_modes local_error_source signed_error_dynamics local_wave_crossings reference_error_states full_field_context residual_joint_law conditional_residual_transport; do
    export PYTHONPATH="$coupled_research/$coupled_module:$PYTHONPATH"
done
