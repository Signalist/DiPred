episode_work="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$episode_work/../output_null_transport/env.sh" || return 1
export PYTHONPATH="$episode_work:$PYTHONPATH"
