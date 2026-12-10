refdir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$refdir/../../residual_campaign/setup.sh"
export PYTHONPATH="$refdir:$refdir/../../residual_campaign:$PYTHONPATH"
