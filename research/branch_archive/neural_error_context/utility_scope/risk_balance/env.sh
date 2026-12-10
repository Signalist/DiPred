risk_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$risk_root/../phase_repair/env.sh" || return 1
export PYTHONPATH="$risk_root:$PYTHONPATH"
