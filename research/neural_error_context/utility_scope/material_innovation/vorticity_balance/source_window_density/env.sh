density_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ":${PYTHONPATH:-}:" == *":$density_dir:"* ]]; then
    return 0
fi
source "$density_dir/../anchor_coordinate/env.sh" || return 1
export PYTHONPATH="$density_dir:$PYTHONPATH"
