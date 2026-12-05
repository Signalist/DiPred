transfer_study="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$transfer_study/../residual_campaign/setup.sh" || return 1
export PYTHONPATH="$transfer_study:$transfer_study/../residual_campaign:$PYTHONPATH"
