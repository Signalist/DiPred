deformation_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$deformation_dir/../source_coverage_state/env.sh" || return 1
export PYTHONPATH="$deformation_dir:$deformation_dir/../source_coverage_state:$PYTHONPATH"
