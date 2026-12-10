phase_transport_span_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$phase_transport_span_dir/../env.sh" || return 1
export PYTHONPATH="$phase_transport_span_dir:$phase_transport_span_dir/..:$PYTHONPATH"
