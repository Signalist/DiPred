phase_innovation_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$phase_innovation_dir/../env.sh" || return 1
export PYTHONPATH="$phase_innovation_dir:$phase_innovation_dir/..:$PYTHONPATH"
