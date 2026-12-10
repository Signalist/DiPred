free_issue_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$free_issue_dir/../correction_confidence/env.sh" || return 1
source "$free_issue_dir/env.sh" || return 1
