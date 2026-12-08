interaction_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$interaction_dir/../subfilter_flux_context/env.sh" || return 1
export PYTHONPATH="$interaction_dir/../subfilter_flux_context:$PYTHONPATH"
