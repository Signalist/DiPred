boundary_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$boundary_dir/../deformation_residual/online_free.sh" || return 1
export PYTHONPATH="$boundary_dir:$PYTHONPATH"
