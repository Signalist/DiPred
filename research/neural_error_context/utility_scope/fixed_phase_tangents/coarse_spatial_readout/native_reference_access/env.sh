reference_access_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$reference_access_dir/../first_lead_credit/env.sh" || return 1
export PYTHONPATH="$reference_access_dir:$PYTHONPATH"
