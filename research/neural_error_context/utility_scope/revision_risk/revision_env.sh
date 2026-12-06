revision_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$revision_root/../observed_error_types/error_type_env.sh" || return 1
export PYTHONPATH="$revision_root:$revision_root/../staggered_issue:$PYTHONPATH"
