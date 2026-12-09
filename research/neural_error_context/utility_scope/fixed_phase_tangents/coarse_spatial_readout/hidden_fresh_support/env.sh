hidden_fresh_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$hidden_fresh_dir/../matched_generator_support/env.sh" || return 1
export PYTHONPATH="$hidden_fresh_dir:$PYTHONPATH"
