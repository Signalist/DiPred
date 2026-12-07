native_hidden_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$native_hidden_dir/../common_observation_band/env.sh" || return 1
export PYTHONPATH="$native_hidden_dir:$PYTHONPATH"
