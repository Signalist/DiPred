coverage_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$coverage_root/../lead_conditioned/lead_env.sh" || return 1
export PYTHONPATH="$coverage_root:$PYTHONPATH"
