measured_support_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$measured_support_root/../../env.sh" || return 1
export PYTHONPATH="$measured_support_root:$measured_support_root/..:$PYTHONPATH"
