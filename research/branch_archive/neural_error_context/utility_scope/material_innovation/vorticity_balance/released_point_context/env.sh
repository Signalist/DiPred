released_point_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$released_point_dir/../native_window_components/env.sh" || return 1
export PYTHONPATH="$released_point_dir:$PYTHONPATH"
