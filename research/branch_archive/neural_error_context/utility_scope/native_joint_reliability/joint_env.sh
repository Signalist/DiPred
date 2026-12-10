joint_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$joint_root/../signed_residual_estimability/estimability_env.sh" || return 1
export PYTHONPATH="$joint_root:$joint_root/../stage_field:$PYTHONPATH"
