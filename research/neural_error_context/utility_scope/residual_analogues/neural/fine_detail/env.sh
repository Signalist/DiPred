fine_detail_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$fine_detail_root/../band_transfer/env.sh" || return 1
export PYTHONPATH="$fine_detail_root:$fine_detail_root/../sampling_diagnostics:$PYTHONPATH"
