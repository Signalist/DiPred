coverage_fit_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$coverage_fit_dir/../observed_regime_transfer/env.sh" || return 1
export PYTHONPATH="$coverage_fit_dir:$PYTHONPATH"
