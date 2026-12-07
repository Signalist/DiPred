joint_expert_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$joint_expert_dir/../issued_forecast_stress/env.sh" || return 1
export PYTHONPATH="$joint_expert_dir:$PYTHONPATH"
