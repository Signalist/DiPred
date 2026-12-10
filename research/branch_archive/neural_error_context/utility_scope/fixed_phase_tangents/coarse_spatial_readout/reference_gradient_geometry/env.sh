gradient_trial_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$gradient_trial_dir/../paired_reference_training/env.sh" || return 1
export PYTHONPATH="$gradient_trial_dir:$PYTHONPATH"
