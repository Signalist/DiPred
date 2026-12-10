innovation_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$innovation_root/../local_complementarity/local_env.sh" || return 1
export PYTHONPATH="$innovation_root:$PYTHONPATH"
