clock_view_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$clock_view_root/../ridge_residual_modality/env.sh" || return 1
export PYTHONPATH="$clock_view_root:$PYTHONPATH"
