ctrl_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$ctrl_here/../../setup.sh" || return 1
export PYTHONPATH="$ctrl_here:$ctrl_here/../../combination:$ctrl_here/../../../transferable_residuals/reference/history_adapt:$PYTHONPATH"
