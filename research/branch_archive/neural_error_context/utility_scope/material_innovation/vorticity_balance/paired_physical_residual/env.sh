paired_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$paired_dir/../episode_kernel_response/env.sh" || return 1
export PYTHONPATH="$paired_dir:$PYTHONPATH"
