tendency_study_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$tendency_study_dir/../coverage_capacity/env.sh" || return 1
export PYTHONPATH="$tendency_study_dir:$PYTHONPATH"
