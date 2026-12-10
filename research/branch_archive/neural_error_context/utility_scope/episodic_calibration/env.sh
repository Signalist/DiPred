cal_scope="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$cal_scope/observed_kinematics/env.sh" || return 1
export PYTHONPATH="$cal_scope/episodic_calibration:$cal_scope/competitive_directions:$PYTHONPATH"
