forecast_ladder_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$forecast_ladder_dir/../env.sh" || return 1
export PYTHONPATH="$forecast_ladder_dir/../persistent_phase:$forecast_ladder_dir:$forecast_ladder_dir/..:$PYTHONPATH"
