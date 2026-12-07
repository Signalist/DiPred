common_band_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$common_band_dir/../state_medium_transfer/env.sh" || return 1
export PYTHONPATH="$common_band_dir:$PYTHONPATH"
