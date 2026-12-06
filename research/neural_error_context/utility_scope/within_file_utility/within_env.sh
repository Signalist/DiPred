within_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$within_root/../revision_risk/revision_env.sh" || return 1
export PYTHONPATH="$within_root:$PYTHONPATH"
