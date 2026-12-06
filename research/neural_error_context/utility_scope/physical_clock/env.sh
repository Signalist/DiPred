clock_scope="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$clock_scope/episodic_calibration/env.sh" || return 1
export PYTHONPATH="$clock_scope/physical_clock:$PYTHONPATH"
