signed_band_transfer_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$signed_band_transfer_root/../support_crossfit/env.sh" || return 1
export PYTHONPATH="$signed_band_transfer_root:$signed_band_transfer_root/../../../spatial_bands:$PYTHONPATH"
