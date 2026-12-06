error_type_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$error_type_root/../observed_innovation/innovation_env.sh" || return 1
export PYTHONPATH="$error_type_root:$PYTHONPATH"
