utility_home="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
utility_repo="$(cd "$utility_home/../../.." && pwd)"
utility_study="${DIPRED_CORRECTOR_DIR:-$utility_repo/Corrector-no-gt}"
if [[ ! -f "$utility_study/flow.py" ]]; then utility_study="$(cd "$utility_repo/.." && pwd)"; fi
source "$utility_study/env.sh"
export PYTHONPATH="$utility_repo/research/residual_campaign:$utility_study:$PYTHONPATH"
