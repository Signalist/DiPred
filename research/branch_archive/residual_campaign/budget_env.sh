# Source from Bash before running the budget evidence scripts.
budget_here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$budget_here/../../env.sh" ]]; then
    source "$budget_here/../../env.sh"
else
    source "$budget_here/../../../env.sh"
fi
