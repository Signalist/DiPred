piv_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$piv_dir/../roughness_readout/env.sh" || return 1
export PYTHONPATH="$piv_dir:$PYTHONPATH"
