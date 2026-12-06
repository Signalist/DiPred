true_history_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$true_history_root/../coverage_conditioning/coverage_env.sh" || return 1
export PYTHONPATH="$true_history_root:$PYTHONPATH"
