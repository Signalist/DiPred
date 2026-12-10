here_sens="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here_sens/../controls/controls_env.sh" || return 1
export PYTHONPATH="$here_sens:$PYTHONPATH"
