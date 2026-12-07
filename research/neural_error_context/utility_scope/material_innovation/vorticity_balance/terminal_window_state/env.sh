terminal_window_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$terminal_window_dir/../native_hidden_crosslead/env.sh" || return 1
export PYTHONPATH="$terminal_window_dir:$PYTHONPATH"
