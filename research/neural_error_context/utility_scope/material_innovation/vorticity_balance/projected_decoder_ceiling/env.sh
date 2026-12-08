decoder_ceiling_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$decoder_ceiling_dir/../projected_support/env.sh" || return 1
export PYTHONPATH="$decoder_ceiling_dir:$PYTHONPATH"
