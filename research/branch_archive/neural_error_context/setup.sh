v5_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$v5_root/../transferable_residuals/setup.sh" || return 1
export PYTHONPATH="$v5_root:$PYTHONPATH"
