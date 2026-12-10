flux_context_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$flux_context_dir/../physical_support_age/env.sh" || return 1
export PYTHONPATH="$flux_context_dir/../physical_support_age:$PYTHONPATH"
