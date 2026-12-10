material_objective_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$material_objective_root/../env.sh" || return 1
export PYTHONPATH="$material_objective_root:$PYTHONPATH"
