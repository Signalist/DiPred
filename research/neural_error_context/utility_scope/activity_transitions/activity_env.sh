activity_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$activity_root/../within_file_utility/within_env.sh" || return 1
export PYTHONPATH="$activity_root:$activity_root/../reverse_observer:$PYTHONPATH"
