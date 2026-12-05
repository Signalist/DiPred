adapt_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
adapt_prior=$(cd "$adapt_dir/../../transferable_residuals" && pwd)
source "$adapt_prior/setup.sh"
export PYTHONPATH="$adapt_dir:$adapt_prior/reference/history_adapt:$adapt_prior/reference:$PYTHONPATH"
