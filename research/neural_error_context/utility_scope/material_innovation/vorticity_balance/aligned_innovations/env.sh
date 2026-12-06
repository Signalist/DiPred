cylinder_innovations_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$cylinder_innovations_root/../correction_confidence/env.sh" || return 1
export PYTHONPATH="$cylinder_innovations_root:$cylinder_innovations_root/../sampling_context:$PYTHONPATH"
