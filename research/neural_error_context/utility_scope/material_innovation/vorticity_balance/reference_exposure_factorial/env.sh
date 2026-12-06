reference_factorial_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$reference_factorial_root/../aligned_innovations/env.sh" || return 1
export PYTHONPATH="$reference_factorial_root:$PYTHONPATH"
