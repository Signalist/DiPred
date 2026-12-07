# Source from the experiment directory in either TS or the campaign worktree.
campaign_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ts_root=${DIPRED_TS_ROOT:-$(cd "$campaign_dir/../.." && pwd)}
if [[ -d "$ts_root/../../.cache/error-context-deps" ]]; then ts_root=$(cd "$ts_root/../.." && pwd); fi
export DIPRED_TS_ROOT="$ts_root"
export DIPRED_SOURCE_ROOT="$ts_root" DIPRED_CORRECTOR_DIR="$ts_root/.cache/error-context-deps/Corrector-no-gt"
export PIV_ARCHIVE="$(cd "$ts_root/../.." && pwd)/OLD/DATASET-5PDE"
export DIPRED_BUDGET_RESEARCH="$ts_root/.cache/error-context-deps/research"
export STUDY_CACHE="$ts_root/.cache/error-context-fields"
source "$DIPRED_BUDGET_RESEARCH/neural_error_context/utility_scope/controls/controls_env.sh"
export PYTHONPATH="$campaign_dir:$campaign_dir/frozen_eval:$DIPRED_BUDGET_RESEARCH/neural_error_context/utility_scope/fixed_history:$DIPRED_BUDGET_RESEARCH/neural_error_context/utility_scope/dynamics:$DIPRED_BUDGET_RESEARCH/neural_error_context/utility_scope/controls:$PYTHONPATH"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
ulimit -c 0
