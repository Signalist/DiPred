combine_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
combine_repo="$(cd "$combine_here/../../.." && pwd)"
combine_study="${DIPRED_CORRECTOR_DIR:-$combine_repo/Corrector-no-gt}"
if [[ ! -f "$combine_study/flow.py" ]]; then combine_study="$(cd "$combine_repo/.." && pwd)"; fi
source "$combine_study/env.sh"
export PYTHONPATH="$combine_repo/research/residual_campaign:$combine_repo/research/transferable_residuals/reference/history_adapt:$combine_study:$PYTHONPATH"
export PYTHONPATH="$combine_here/..:$combine_repo/research/transferable_residuals:$PYTHONPATH"
